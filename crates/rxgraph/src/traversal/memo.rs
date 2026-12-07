//! Opt-in, per-search transition caching for deterministic Rust kernels.

use std::result::Result;
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    hash::{BuildHasherDefault, Hash, Hasher},
    marker::PhantomData,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use ahash::RandomState;
use anyhow::{Result as AnyResult, anyhow};

use crate::{
    EdgeIndex, Graph, GraphId, GraphPath, NodeIndex, SearchOptions, SearchResult, SearchStats,
};

use super::{
    algo::{GraphSearchAdapter, materialize_path},
    engine::{self, Action, Candidate, PathEntry, SearchAdapter, cursor::GraphCursor},
    kernel::{EdgeCtx, Kernel, PayloadCache},
};

/// A kernel whose transitions can be reused within a search.
///
/// For a fixed graph, kernel, edge and path depth, equal keys must imply identical
/// transition behavior, including rejection, errors, completion, and the entire
/// child state. Transitions must not rely on side effects or other mutable
/// context. Keys must remain stable while their states are used. Hash collisions
/// are checked using equality.
///
/// A compact key can avoid hashing a large state, but it must satisfy this
/// contract; a fingerprint alone is not a safe key if it can collide.
pub trait MemoizableKernel: Kernel {
    type Key: Clone + Eq + Hash + Send;

    fn state_key(&self, state: &Self::State) -> Self::Key;

    /// Wrap this kernel in a bounded cache usable by the other native searches.
    /// Construct a fresh wrapper for each search.
    fn memoized(self, capacity: usize) -> MemoizedKernel<Self>
    where
        Self: Sized,
    {
        MemoizedKernel::new(self, capacity)
    }
}

/// A bounded cache around a deterministic kernel. Cache shards are shared
/// across workers and scoped to this wrapper's lifetime.
pub struct MemoizedKernel<K: MemoizableKernel> {
    kernel: K,
    capacity: usize,
    hash_builder: RandomState,
    shards: Vec<MemoShard<K::Key, K::State>>,
}

struct MemoShard<K, S> {
    capacity: usize,
    entries: Mutex<Entries<K, S>>,
}

impl<K: MemoizableKernel> MemoizedKernel<K> {
    fn new(kernel: K, capacity: usize) -> Self {
        // Keep small caches in fewer shards so they can hold a useful hot set.
        let count = (capacity / 64).clamp(1, 32).next_power_of_two();
        let shards = (0..count)
            .map(|i| MemoShard {
                capacity: capacity / count + usize::from(i < capacity % count),
                entries: Mutex::new(Entries::new()),
            })
            .collect();
        Self {
            kernel,
            capacity,
            hash_builder: RandomState::new(),
            shards,
        }
    }
}

impl<K: MemoizableKernel> Kernel for MemoizedKernel<K> {
    type State = K::State;

    fn initial_state(
        &self,
        graph: &Graph,
        start: NodeIndex,
    ) -> Result<Self::State, crate::GraphError> {
        self.kernel.initial_state(graph, start)
    }

    fn transition(
        &self,
        cx: &EdgeCtx<'_, Self::State>,
    ) -> Result<crate::Transition<Self::State>, crate::GraphError> {
        if self.capacity == 0 {
            return self.kernel.transition(cx);
        }
        let key = MemoKey::new(
            cx.edge_index(),
            cx.depth(),
            self.kernel.state_key(cx.state()),
            &self.hash_builder,
        );
        // Leave the high and low bits available to the hash table's own probes.
        let shard = &self.shards[((key.hash >> 32) as usize) & (self.shards.len() - 1)];
        {
            let entries = shard
                .entries
                .lock()
                .map_err(|_| anyhow!("memo cache poisoned"))?;
            if let Some(value) = entries.values.get(&key) {
                return Ok(match value.clone() {
                    None => crate::Transition::Reject,
                    Some((state, Action::Continue)) => crate::Transition::Continue(state),
                    Some((state, Action::Yield)) => crate::Transition::Yield(state),
                    Some((state, Action::Complete)) => crate::Transition::Complete(state),
                });
            }
        }
        let result = self.kernel.transition(cx)?;
        let value = match &result {
            crate::Transition::Reject => None,
            crate::Transition::Continue(state) => Some((state.clone(), Action::Continue)),
            crate::Transition::Yield(state) => Some((state.clone(), Action::Yield)),
            crate::Transition::Complete(state) => Some((state.clone(), Action::Complete)),
        };
        let mut entries = shard
            .entries
            .lock()
            .map_err(|_| anyhow!("memo cache poisoned"))?;
        // Another worker may have computed this key while the lock was released.
        if !entries.values.contains_key(&key) {
            if entries.order.len() == shard.capacity {
                let oldest = entries.order.pop_front().expect("full cache has entries");
                entries.values.remove(&oldest);
            }
            entries.order.push_back(key.clone());
            entries.values.insert(key, value);
        }
        Ok(result)
    }

    fn possible_targets<'a>(
        &'a self,
        cx: &super::targets::TargetCtx<'_, Self::State>,
    ) -> Result<Option<std::borrow::Cow<'a, [NodeIndex]>>, crate::GraphError> {
        self.kernel.possible_targets(cx)
    }

    fn targets_depend_on_child_state(&self) -> bool {
        self.kernel.targets_depend_on_child_state()
    }
}

/// Per-search cache capacity and expanded BFS state retention.
#[derive(Debug, Clone, Copy, Default)]
pub struct MemoOptions {
    /// Maximum cached entries shared among all workers. Zero disables caching.
    pub capacity: usize,
    /// Release expanded BFS path states when intermediate history is not requested.
    pub release_expanded: bool,
}

// Preserve the original prototype's capacity-only behavior.
impl From<usize> for MemoOptions {
    fn from(capacity: usize) -> Self {
        Self {
            capacity,
            release_expanded: true,
        }
    }
}

// A search-wide budget shared by the otherwise worker-local caches. A slot is
// reserved once; subsequent replacements are local and need no atomic update.
struct Budget {
    capacity: usize,
    reserved: AtomicUsize,
}

impl Budget {
    fn new(capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            capacity,
            reserved: AtomicUsize::new(0),
        })
    }

    fn reserve(&self) -> bool {
        let mut used = self.reserved.load(Ordering::Relaxed);
        loop {
            if used >= self.capacity {
                return false;
            }
            match self.reserved.compare_exchange_weak(
                used,
                used + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => used = actual,
            }
        }
    }
}

#[derive(Clone, Eq, PartialEq)]
struct MemoKey<K> {
    hash: u64,
    edge: EdgeIndex,
    depth: usize,
    state: K,
}

impl<K: Hash> MemoKey<K> {
    fn new(edge: EdgeIndex, depth: usize, state: K, hash_builder: &RandomState) -> Self {
        Self {
            hash: hash_builder.hash_one((edge, depth, &state)),
            edge,
            depth,
            state,
        }
    }
}

impl<K> Hash for MemoKey<K> {
    fn hash<H: Hasher>(&self, hasher: &mut H) {
        hasher.write_u64(self.hash);
    }
}

/// Keys already carry a randomized hash, shared by lookup, insertion and eviction.
#[derive(Default)]
struct Prehashed(u64);

impl Hasher for Prehashed {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {
        unreachable!("memo key must write exactly one u64");
    }

    fn write_u64(&mut self, hash: u64) {
        self.0 = hash;
    }
}

struct Entries<K, S> {
    values: HashMap<MemoKey<K>, Option<(S, Action)>, BuildHasherDefault<Prehashed>>,
    order: VecDeque<MemoKey<K>>,
}

impl<K, S> Entries<K, S> {
    fn new() -> Self {
        Self {
            values: HashMap::default(),
            order: VecDeque::new(),
        }
    }
}

pub(crate) struct MemoCache<C, K, S> {
    inner: C,
    entries: RefCell<Entries<K, S>>,
    hash_builder: RandomState,
    budget: Arc<Budget>,
}

struct MemoAdapter<'k, A, K> {
    inner: A,
    kernel: &'k K,
    budget: Arc<Budget>,
    release_expanded: bool,
}

impl<'g, 'k, K, P> SearchAdapter for MemoAdapter<'k, GraphSearchAdapter<'g, 'k, K, P, K::State>, K>
where
    K: MemoizableKernel,
    P: Fn(&K::State) -> AnyResult<K::State>,
{
    type State = Option<K::State>;
    type Path = GraphPath<'g, K::State>;
    type Cache = MemoCache<PayloadCache, K::Key, K::State>;

    fn node_index(&self, external: GraphId<'_>) -> AnyResult<Option<NodeIndex>> {
        self.inner.node_index(external)
    }
    fn initial_state(&self, node: NodeIndex) -> AnyResult<Self::State> {
        self.inner.initial_state(node).map(Some)
    }
    fn dense_node_count(&self) -> Option<usize> {
        self.inner.dense_node_count()
    }
    fn prefetches_outgoing(&self) -> bool {
        self.inner.prefetches_outgoing()
    }
    fn prefetch_outgoing(&self, nodes: &[NodeIndex]) -> AnyResult<()> {
        self.inner.prefetch_outgoing(nodes)
    }
    fn out_degree(&self, node: NodeIndex) -> AnyResult<usize> {
        self.inner.out_degree(node)
    }
    fn for_each_range<F>(
        &self,
        node: NodeIndex,
        start: usize,
        end: usize,
        visit: F,
    ) -> AnyResult<()>
    where
        F: FnMut(EdgeIndex, NodeIndex) -> AnyResult<bool>,
    {
        self.inner.for_each_range(node, start, end, visit)
    }
    fn make_cache(&self) -> Self::Cache {
        MemoCache {
            inner: self.inner.make_cache(),
            entries: RefCell::new(Entries::new()),
            hash_builder: RandomState::new(),
            budget: Arc::clone(&self.budget),
        }
    }
    fn can_release_expanded_states(&self) -> bool {
        self.release_expanded
    }
    fn eval_edge(
        &self,
        candidate: Candidate,
        state: &Self::State,
        cache: &Self::Cache,
    ) -> AnyResult<Option<(Self::State, Action)>> {
        let state = state.as_ref().expect("only unexpanded paths are evaluated");
        if cache.budget.capacity == 0 {
            return self
                .inner
                .eval_edge(candidate, state, &cache.inner)
                .map(|result| result.map(|(state, stop)| (Some(state), stop)));
        }
        let key = MemoKey::new(
            candidate.edge,
            candidate.depth,
            self.kernel.state_key(state),
            &cache.hash_builder,
        );
        if let Some(result) = cache.entries.borrow().values.get(&key) {
            return Ok(result.clone().map(|(state, stop)| (Some(state), stop)));
        }
        let result = self.inner.eval_edge(candidate, state, &cache.inner)?;
        let mut entries = cache.entries.borrow_mut();
        if !cache.budget.reserve() {
            if let Some(old) = entries.order.pop_front() {
                entries.values.remove(&old);
            } else {
                // Other workers hold the entire budget.
                return Ok(result.map(|(state, stop)| (Some(state), stop)));
            }
        }
        entries.order.push_back(key.clone());
        entries.values.insert(key, result.clone());
        Ok(result.map(|(state, stop)| (Some(state), stop)))
    }
    fn materialize(
        &self,
        arena: &[PathEntry<Self::State>],
        path: usize,
        history: bool,
    ) -> AnyResult<Self::Path> {
        materialize_path(self.inner.graph, arena, path, history, |state| {
            (self.inner.project)(state.as_ref().expect("requested path state is retained"))
        })
    }
}

impl Graph {
    /// Enumerates paths while reusing transitions of a deterministic kernel.
    ///
    /// The capacity bounds cached entries across the entire search, not bytes.
    /// Entries are worker-local and evicted in insertion order when full; a
    /// capacity of zero disables caching. Errors are not cached. `MemoOptions`
    /// controls BFS state release independently; a bare capacity retains the
    /// prototype's original behavior of releasing expanded states.
    pub fn search_memoized<K: MemoizableKernel + Sync>(
        &self,
        kernel: K,
        run: SearchOptions,
        options: impl Into<MemoOptions>,
    ) -> Result<SearchResult<'_, K::State>, crate::GraphError>
    where
        K::State: Send + Sync,
    {
        if run.optimizations.is_some() {
            return Err(crate::GraphError::message(
                "use a memoized kernel with target-aware search",
            ));
        }
        let options = options.into();
        let adapter = MemoAdapter {
            inner: GraphSearchAdapter {
                graph: self,
                kernel: &kernel,
                project: |state: &K::State| Ok(state.clone()),
                output: PhantomData,
            },
            kernel: &kernel,
            budget: Budget::new(options.capacity),
            release_expanded: options.release_expanded,
        };
        let result = engine::search(&adapter, run.into())?;
        Ok(SearchResult {
            paths: result.paths,
            stats: result.stats,
        })
    }

    /// Starts a pull stream with a bounded transition cache scoped to the stream.
    /// See [`Graph::search_memoized`] for cache and state-release behavior.
    pub fn search_memoized_batches<K: MemoizableKernel + Sync>(
        &self,
        kernel: K,
        run: SearchOptions,
        batch_size: usize,
        options: impl Into<MemoOptions>,
    ) -> Result<MemoizedGraphSearchStream<'_, K>, crate::GraphError>
    where
        K::State: Send + Sync,
    {
        if batch_size == 0 {
            return Err(crate::GraphError::message("batch_size must be at least 1"));
        }
        if run.optimizations.is_some() {
            return Err(crate::GraphError::message(
                "use a memoized kernel with target-aware search",
            ));
        }
        let options = options.into();
        Ok(MemoizedGraphSearchStream {
            graph: self,
            kernel,
            cursor: GraphCursor::new(run.into())?,
            batch_size,
            budget: Budget::new(options.capacity),
            release_expanded: options.release_expanded,
        })
    }
}

type MemoCursor<K> = GraphCursor<
    Option<<K as Kernel>::State>,
    MemoCache<PayloadCache, <K as MemoizableKernel>::Key, <K as Kernel>::State>,
>;

/// A native graph stream with worker-local, search-scoped transition caches.
pub struct MemoizedGraphSearchStream<'g, K: MemoizableKernel> {
    graph: &'g Graph,
    kernel: K,
    cursor: MemoCursor<K>,
    batch_size: usize,
    budget: Arc<Budget>,
    release_expanded: bool,
}

impl<K: MemoizableKernel> MemoizedGraphSearchStream<'_, K> {
    pub fn stats(&self) -> SearchStats {
        self.cursor.stats()
    }
    pub fn close(&mut self) {
        self.cursor.close();
    }
}

impl<'g, K: MemoizableKernel + Sync> Iterator for MemoizedGraphSearchStream<'g, K>
where
    K::State: Send + Sync,
{
    type Item = Result<Vec<GraphPath<'g, K::State>>, crate::GraphError>;
    fn next(&mut self) -> Option<Self::Item> {
        let adapter = MemoAdapter {
            inner: GraphSearchAdapter {
                graph: self.graph,
                kernel: &self.kernel,
                project: |state: &K::State| Ok(state.clone()),
                output: PhantomData,
            },
            kernel: &self.kernel,
            budget: Arc::clone(&self.budget),
            release_expanded: self.release_expanded,
        };
        self.cursor
            .next_batch(&adapter, self.batch_size)
            .map_err(Into::into)
            .transpose()
    }
}

impl<K: MemoizableKernel> Drop for MemoizedGraphSearchStream<'_, K> {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::Budget;
    use rayon::prelude::*;

    #[test]
    fn shared_budget_is_bounded_under_contention() {
        let budget = Budget::new(73);
        let reserved = (0..10_000)
            .into_par_iter()
            .filter(|_| budget.reserve())
            .count();
        assert_eq!(reserved, 73);
        assert!(!budget.reserve());
        assert!(!Budget::new(0).reserve());
    }
}
