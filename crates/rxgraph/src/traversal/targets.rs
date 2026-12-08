//! Conservative per-path bounds on possible emitted-path nodes.
use std::{borrow::Cow, sync::Arc};

use super::{
    algo::{GraphSearchAdapter, materialize_path},
    engine::{self, Action, Candidate, PathEntry, RunConfig, SearchAdapter, SearchOutput},
    kernel::{EdgeCtx, Kernel, PayloadCache},
};
use crate::{EdgeIndex, GraphStorage as Graph, NodeId, NodeIndex};
use anyhow::{Context, Result, bail};

/// Context for an optional conservative bound on possible emitted-path nodes.
/// Edge contexts use the original graph direction. A pre-transition call has
/// no child state; a post-transition call has both parent and child state.
/// Parent state is also absent when exact evaluation is deferred. A stateless
/// start bound can be used to prepare a reverse reachability index.
pub enum TargetCtx<'a, S> {
    /// A path beginning at `start`.
    Start {
        /// Graph used for this search.
        graph: &'a Graph,
        /// Internal starting node ID.
        start: NodeId,
        /// Initial state, if it has been computed.
        state: Option<&'a S>,
    },
    /// A candidate edge, before or after evaluating its transition.
    Edge {
        /// Topology and payloads for the edge.
        edge: EdgeCtx<'a, ()>,
        /// Parent state, if it has been computed.
        parent: Option<&'a S>,
        /// Child state, after an accepted transition.
        child: Option<&'a S>,
    },
}

/// Optional search optimizations for target-aware Rust kernels.
#[derive(Debug, Clone, Copy, Default)]
pub struct TargetOptions {
    /// Whether exact transitions run incrementally or at candidate endings.
    pub evaluation: Evaluation,
    /// Precompute reverse reachability from initial targets when available.
    pub reverse: bool,
    /// Drop expanded BFS states when intermediate states are not requested.
    pub release_expanded: bool,
}

/// When to evaluate exact kernel transitions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Evaluation {
    /// Evaluate the kernel on every accepted candidate edge.
    #[default]
    Incremental,
    /// Replay exact transitions when a possible ending is encountered.
    /// The kernel and bound hook must be deterministic and allow skipped calls.
    /// `SearchStats::evaluated_edges` counts candidate topology evaluations; it
    /// does not count exact transition invocations performed during replay.
    /// Shared prefixes can be evaluated repeatedly without memoization.
    Lazy,
}

/// `None` is unknown; `Some` is a sorted set of internal ending nodes.
pub(crate) type TargetBound = Option<Arc<[NodeIndex]>>;

fn resolve(graph: &Graph, ids: Option<Cow<'_, [NodeId]>>) -> Result<TargetBound> {
    normalize_target(ids, Some(graph.node_count()))
}

pub(crate) fn normalize_target(
    ids: Option<Cow<'_, [NodeId]>>,
    count: Option<usize>,
) -> Result<TargetBound> {
    ids.map(|ids| {
        let mut nodes = ids
            .iter()
            .copied()
            .map(|id| {
                if count.is_some_and(|count| id.0 >= count) {
                    bail!("unknown target node {id}");
                }
                let index = NodeIndex::try_from(id.0)
                    .map_err(|_| anyhow::anyhow!("unknown target node {id}"))?;
                if index == NodeIndex::MAX {
                    bail!("unknown target node {id}");
                }
                Ok(index)
            })
            .collect::<Result<Vec<NodeIndex>>>()?;
        nodes.sort_unstable();
        nodes.dedup();
        Ok(Arc::from(nodes))
    })
    .transpose()
}

/// No additional restriction when a borrowed set equals the current bound.
pub(crate) fn normalize_refinement(
    ids: Option<Cow<'_, [NodeId]>>,
    count: Option<usize>,
    current: &TargetBound,
) -> Result<TargetBound> {
    if let (Some(ids), Some(current)) = (&ids, current)
        && ids.len() == current.len()
        && ids
            .iter()
            .zip(current.iter())
            .all(|(id, current)| id.0 == usize::from(*current))
    {
        return Ok(None);
    }
    normalize_target(ids, count)
}

pub(crate) fn intersect(old: &TargetBound, new: TargetBound) -> TargetBound {
    match (old, new) {
        (None, new) => new,
        (Some(old), None) => Some(old.clone()),
        (Some(old), Some(new)) if old.as_ref() == new.as_ref() => Some(Arc::clone(old)),
        (Some(old), Some(new)) => Some(Arc::from(
            old.iter()
                .copied()
                .filter(|n| new.binary_search(n).is_ok())
                .collect::<Vec<_>>(),
        )),
    }
}

pub(crate) fn initial_bound<K: Kernel>(
    graph: &Graph,
    kernel: &K,
    start: NodeIndex,
    state: Option<&K::State>,
) -> Result<TargetBound> {
    resolve(
        graph,
        kernel.possible_targets(&TargetCtx::Start {
            graph,
            start: start.into(),
            state,
        })?,
    )
}

fn edge_update<K: Kernel>(
    graph: &Graph,
    kernel: &K,
    candidate: Candidate,
    states: (Option<&K::State>, Option<&K::State>),
    cache: &PayloadCache,
    current: &TargetBound,
) -> Result<TargetBound> {
    let (parent, child) = states;
    let unit = ();
    let edge = EdgeCtx::new(graph, candidate, &unit, cache);
    normalize_refinement(
        kernel.possible_targets(&TargetCtx::Edge {
            edge,
            parent,
            child,
        })?,
        Some(graph.node_count()),
        current,
    )
}

pub(crate) enum Reverse {
    PerTarget {
        ids: Vec<NodeIndex>,
        masks: Vec<u64>,
    },
    Coarse(Vec<bool>),
}

impl Reverse {
    pub(crate) fn reachable(&self, node: NodeIndex, targets: &TargetBound) -> bool {
        match (self, targets) {
            (_, Some(ids)) if ids.is_empty() => false,
            (Self::Coarse(keep), _) => keep[usize::from(node)],
            (Self::PerTarget { ids, masks }, bound) => {
                let Some(bound) = bound else {
                    return masks[usize::from(node)] != 0;
                };
                let mut active = 0u64;
                for target in bound.iter() {
                    if let Ok(index) = ids.binary_search(target) {
                        active |= 1 << index;
                    }
                }
                masks[usize::from(node)] & active != 0
            }
        }
    }
}

/// Build reverse reachability for any dense topology backend.
pub(crate) fn build_reverse_for<A: TargetBackend>(
    adapter: &A,
    run: &RunConfig,
    enabled: bool,
) -> Result<Option<Reverse>> {
    if !enabled || run.start_nodes.is_empty() || run.max_paths == Some(0) {
        return Ok(None);
    }
    let deadline = run.deadline;
    deadline.check()?;
    let mut targets = Vec::new();
    for (index, external) in run.start_nodes.iter().enumerate() {
        deadline.check_every(index)?;
        let start = adapter
            .resolve_node(*external)?
            .with_context(|| format!("unknown start node {external}"))?;
        let Some(ids) = adapter.possible_start(start, None)? else {
            return Ok(None);
        };
        targets.extend(ids.iter().copied());
    }
    targets.sort_unstable();
    targets.dedup();
    let count = adapter
        .dense_node_count()
        .context("reverse preprocessing requires a dense, enumerable topology")?;
    if targets.iter().any(|&node| usize::from(node) >= count) {
        bail!("target node is out of range");
    }
    if deadline.enabled()
        && !targets.is_empty()
        && let Some(graph) = adapter.graph()
    {
        graph
            .repo
            .try_prepare_incoming(|i| deadline.check_every(i))?;
    }
    let incoming = if adapter.graph().is_none() {
        let mut incoming = vec![Vec::new(); count];
        for src in 0..count {
            deadline.check_every(src)?;
            let degree = adapter.out_degree(NodeIndex(src as u32))?;
            let mut visited = 0;
            adapter.for_each_range(NodeIndex(src as u32), 0, degree, |_, dest| {
                visited += 1;
                deadline.check_every(visited)?;
                let sources = incoming
                    .get_mut(usize::from(dest))
                    .context("edge destination outside dense topology")?;
                sources.push(NodeIndex(src as u32));
                Ok(true)
            })?;
        }
        Some(incoming)
    } else {
        None
    };
    if targets.len() <= 8 && count.saturating_mul(8) <= 128 * 1024 * 1024 {
        let mut masks = vec![0u64; count];
        for (index, &target) in targets.iter().enumerate() {
            let bit = 1u64 << index;
            let mut queue = vec![target];
            masks[usize::from(target)] |= bit;
            let mut head = 0;
            while let Some(&node) = queue.get(head) {
                deadline.check_every(head)?;
                head += 1;
                for (index, source) in adapter
                    .graph()
                    .into_iter()
                    .flat_map(|g| g.repo.incoming(node))
                    .chain(
                        incoming
                            .as_ref()
                            .into_iter()
                            .flat_map(|v| v[usize::from(node)].iter().copied()),
                    )
                    .enumerate()
                {
                    deadline.check_every(index + 1)?;
                    if masks[usize::from(source)] & bit == 0 {
                        masks[usize::from(source)] |= bit;
                        queue.push(source);
                    }
                }
            }
        }
        Ok(Some(Reverse::PerTarget {
            ids: targets,
            masks,
        }))
    } else {
        let mut keep = vec![false; count];
        let mut queue = Vec::new();
        for (index, target) in targets.into_iter().enumerate() {
            deadline.check_every(index)?;
            if !keep[usize::from(target)] {
                keep[usize::from(target)] = true;
                queue.push(target);
            }
        }
        let mut head = 0;
        while let Some(&node) = queue.get(head) {
            deadline.check_every(head)?;
            head += 1;
            for (index, source) in adapter
                .graph()
                .into_iter()
                .flat_map(|g| g.repo.incoming(node))
                .chain(
                    incoming
                        .as_ref()
                        .into_iter()
                        .flat_map(|v| v[usize::from(node)].iter().copied()),
                )
                .enumerate()
            {
                deadline.check_every(index + 1)?;
                if !keep[usize::from(source)] {
                    keep[usize::from(source)] = true;
                    queue.push(source);
                }
            }
        }
        Ok(Some(Reverse::Coarse(keep)))
    }
}

#[derive(Clone)]
pub(crate) struct TargetState<S> {
    pub(crate) state: Option<S>,
    pub(crate) targets: TargetBound,
}

/// Operations required to apply target refinement to an arbitrary search backend.
pub(crate) trait TargetBackend: SearchAdapter {
    fn possible_start(&self, node: NodeIndex, state: Option<&Self::State>) -> Result<TargetBound>;
    fn possible_edge(
        &self,
        edge: Candidate,
        states: (Option<&Self::State>, Option<&Self::State>),
        cache: &Self::Cache,
        current: &TargetBound,
    ) -> Result<TargetBound>;
    fn target_needs_post(&self) -> bool;
    fn graph(&self) -> Option<&Graph>;
    fn materialize_target(
        &self,
        arena: &[PathEntry<TargetState<Self::State>>],
        path: usize,
        history: bool,
    ) -> Result<Self::Path>;
    fn materialize_lazy(
        &self,
        arena: &[PathEntry<super::lazy::LazyState<Self::State>>],
        path: usize,
        history: bool,
    ) -> Result<Self::Path>;
}

impl<K: Kernel, P: Fn(&K::State) -> Result<O>, O> TargetBackend
    for GraphSearchAdapter<'_, '_, K, P, O>
{
    fn possible_start(&self, node: NodeIndex, state: Option<&Self::State>) -> Result<TargetBound> {
        initial_bound(self.graph, self.kernel, node, state)
    }
    fn possible_edge(
        &self,
        edge: Candidate,
        states: (Option<&Self::State>, Option<&Self::State>),
        cache: &Self::Cache,
        current: &TargetBound,
    ) -> Result<TargetBound> {
        edge_update(self.graph, self.kernel, edge, states, cache, current)
    }
    fn target_needs_post(&self) -> bool {
        self.kernel.targets_depend_on_child_state()
    }
    fn graph(&self) -> Option<&Graph> {
        Some(self.graph)
    }
    fn materialize_target(
        &self,
        arena: &[PathEntry<TargetState<Self::State>>],
        path: usize,
        history: bool,
    ) -> Result<Self::Path> {
        materialize_path(self.graph, arena, path, history, |entry| {
            (self.project)(entry.state.as_ref().expect("requested state retained"))
        })
    }
    fn materialize_lazy(
        &self,
        arena: &[PathEntry<super::lazy::LazyState<Self::State>>],
        path: usize,
        history: bool,
    ) -> Result<Self::Path> {
        super::lazy::materialize_graph_lazy(self.graph, arena, path, history, &self.project)
    }
}

pub(crate) struct TargetAdapter<'k, A> {
    pub(crate) inner: A,
    pub(crate) reverse: Option<&'k Reverse>,
    pub(crate) release: bool,
}

impl<A: TargetBackend> SearchAdapter for TargetAdapter<'_, A> {
    type State = TargetState<A::State>;
    type Path = A::Path;
    type Cache = A::Cache;
    fn node_index(&self, id: NodeId) -> Result<Option<NodeIndex>> {
        self.inner.node_index(id)
    }
    fn initial_state(&self, node: NodeIndex) -> Result<Self::State> {
        let initial = self.inner.possible_start(node, None)?;
        if initial.as_ref().is_some_and(|nodes| nodes.is_empty()) {
            return Ok(TargetState {
                state: None,
                targets: initial,
            });
        }
        let state = self.inner.initial_state(node)?;
        let next = self.inner.possible_start(node, Some(&state))?;
        Ok(TargetState {
            state: Some(state),
            targets: intersect(&initial, next),
        })
    }
    fn dense_node_count(&self) -> Option<usize> {
        self.inner.dense_node_count()
    }
    fn prefetches_outgoing(&self) -> bool {
        self.inner.prefetches_outgoing()
    }
    fn prefetch_outgoing(&self, nodes: &[NodeIndex]) -> Result<()> {
        self.inner.prefetch_outgoing(nodes)
    }
    fn out_degree(&self, node: NodeIndex) -> Result<usize> {
        self.inner.out_degree(node)
    }
    fn for_each_range<F>(&self, node: NodeIndex, start: usize, end: usize, visit: F) -> Result<()>
    where
        F: FnMut(EdgeIndex, NodeIndex) -> Result<bool>,
    {
        self.inner.for_each_range(node, start, end, visit)
    }
    fn make_cache(&self) -> Self::Cache {
        self.inner.make_cache()
    }
    fn can_release_expanded_states(&self) -> bool {
        self.release
    }
    fn eval_edge(
        &self,
        candidate: Candidate,
        state: &Self::State,
        cache: &Self::Cache,
    ) -> Result<Option<(Self::State, Action)>> {
        let dest = candidate.dest;
        if state.targets.as_ref().is_some_and(|nodes| nodes.is_empty()) {
            return Ok(None);
        }
        let parent = state.state.as_ref().expect("unexpanded path state");
        let update =
            self.inner
                .possible_edge(candidate, (Some(parent), None), cache, &state.targets)?;
        let bound = match update {
            None => Cow::Borrowed(&state.targets),
            Some(update) => Cow::Owned(intersect(&state.targets, Some(update))),
        };
        if bound
            .as_ref()
            .as_ref()
            .is_some_and(|nodes| nodes.is_empty())
            || self
                .reverse
                .is_some_and(|r| !r.reachable(dest, bound.as_ref()))
        {
            return Ok(None);
        }
        let Some((child, stop)) = self.inner.eval_edge(candidate, parent, cache)? else {
            return Ok(None);
        };
        let update = if self.inner.target_needs_post() {
            self.inner.possible_edge(
                candidate,
                (Some(parent), Some(&child)),
                cache,
                bound.as_ref(),
            )?
        } else {
            None
        };
        let bound = match update {
            None => bound.into_owned(),
            Some(update) => intersect(bound.as_ref(), Some(update)),
        };
        if stop.emits()
            && bound
                .as_ref()
                .is_some_and(|ids| ids.binary_search(&dest).is_err())
        {
            bail!("possible_targets excluded a completed path ending");
        }
        if bound.as_ref().is_some_and(|nodes| nodes.is_empty())
            || self.reverse.is_some_and(|r| !r.reachable(dest, &bound))
        {
            return Ok(None);
        }
        Ok(Some((
            TargetState {
                state: Some(child),
                targets: bound,
            },
            stop,
        )))
    }
    fn materialize(
        &self,
        arena: &[PathEntry<Self::State>],
        path: usize,
        history: bool,
    ) -> Result<Self::Path> {
        self.inner.materialize_target(arena, path, history)
    }
}

pub(crate) fn search<A>(
    adapter: A,
    run: RunConfig,
    optimizations: Option<TargetOptions>,
) -> Result<SearchOutput<A::Path>>
where
    A: TargetBackend + Sync,
    A::State: Send + Sync,
    A::Cache: Send,
    A::Path: Send,
{
    let Some(options) = optimizations else {
        return engine::search(&adapter, run);
    };
    let reverse = build_reverse_for(&adapter, &run, options.reverse)?;
    match options.evaluation {
        Evaluation::Incremental => engine::search(
            &TargetAdapter {
                inner: adapter,
                reverse: reverse.as_ref(),
                release: options.release_expanded,
            },
            run,
        ),
        Evaluation::Lazy => engine::search(
            &super::lazy::LazyAdapter {
                inner: adapter,
                reverse: reverse.as_ref(),
                retain_history: run.intermediate_states,
                release_expanded: options.release_expanded,
            },
            run,
        ),
    }
}
