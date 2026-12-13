use std::collections::{HashMap, VecDeque, hash_map::Entry};

use anyhow::{Context, Result, bail};
use rayon::prelude::*;

use crate::{
    graph::{EdgeIndex, NodeId, NodeIndex},
    traversal::{
        SearchOptions, SearchStats, config::TraversalStrategy, progress::Progress,
        timeout::Deadline,
    },
};

const MIN_PAR_FRONTIER: usize = 512;
const MIN_PAR_EDGES: usize = 8_192;
const MIN_PAR_DFS_PATHS: usize = 64;

type VisitCounts = HashMap<NodeIndex, usize>;

pub(crate) struct SearchOutput<P> {
    pub(crate) paths: Vec<P>,
    pub(crate) stats: SearchStats,
}

pub(crate) trait SearchAdapter {
    type State: Clone;
    type Path;
    type Cache;

    fn prepare(&self, _deadline: Deadline) -> Result<()> {
        Ok(())
    }
    fn node_index(&self, external: NodeId) -> Result<Option<NodeIndex>>;
    fn resolve_node(&self, node: crate::NodeId) -> Result<Option<NodeIndex>> {
        self.node_index(node)
    }
    fn initial_state(&self, node: NodeIndex) -> Result<Self::State>;
    fn dense_node_count(&self) -> Option<usize> {
        None
    }
    fn prefetches_outgoing(&self) -> bool {
        false
    }
    fn prefetch_outgoing(&self, _nodes: &[NodeIndex]) -> Result<()> {
        Ok(())
    }
    fn out_degree(&self, node: NodeIndex) -> Result<usize>;
    fn for_each_range<F>(&self, node: NodeIndex, start: usize, end: usize, visit: F) -> Result<()>
    where
        F: FnMut(EdgeIndex, NodeIndex) -> Result<bool>;
    fn make_cache(&self) -> Self::Cache;
    fn can_release_expanded_states(&self) -> bool {
        true
    }
    fn eval_edge(
        &self,
        candidate: Candidate,
        state: &Self::State,
        cache: &Self::Cache,
    ) -> Result<Option<(Self::State, Action)>>;
    fn materialize(
        &self,
        path: &PathView<Self::State>,
        intermediate_states: bool,
    ) -> Result<Self::Path>;
}

/// Path-relative metadata for one candidate transition.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate {
    pub(crate) src: NodeIndex,
    pub(crate) edge: EdgeIndex,
    pub(crate) dest: NodeIndex,
    pub(crate) depth: usize,
}

/// Borrowed path shared by traversal strategies and materializers.
pub(crate) enum PathView<'a, S> {
    Bfs {
        steps: &'a [BfsStep],
        states: &'a [Option<S>],
        leaf: &'a BfsStep,
        leaf_state: &'a S,
        depth: usize,
    },
    Dfs {
        steps: &'a [DfsStep],
        states: &'a [S],
        terminal: Option<(&'a DfsStep, &'a S)>,
    },
}

/// BFS frontier paths share prefixes through parent links.
/// Parent is `u32::MAX` for a root; a root has no incoming edge.
#[derive(Clone, Copy)]
pub(crate) struct BfsStep {
    pub(crate) node: NodeIndex,
    pub(crate) edge: EdgeIndex,
    pub(crate) parent: u32,
}

/// DFS backtracks along one active path, so parents are implicit in the stack.
#[derive(Clone, Copy)]
pub(crate) struct DfsStep {
    pub(crate) node: NodeIndex,
    pub(crate) incoming_edge: Option<EdgeIndex>,
}

pub(crate) struct PathNodeView<'a, S> {
    pub(crate) node: NodeIndex,
    pub(crate) incoming_edge: Option<EdgeIndex>,
    state: Option<&'a S>,
}
impl<S> Copy for PathNodeView<'_, S> {}
impl<S> Clone for PathNodeView<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<'a, S> PathNodeView<'a, S> {
    pub(crate) fn state(&self) -> &'a S {
        self.state.expect("active path or requested history")
    }
}
pub(crate) enum PathViewEntries<'a, S> {
    Bfs {
        steps: &'a [BfsStep],
        states: &'a [Option<S>],
        next: Option<u32>,
        leaf: Option<(&'a BfsStep, &'a S)>,
    },
    Dfs {
        steps: &'a [DfsStep],
        states: &'a [S],
        next: usize,
        terminal: Option<(&'a DfsStep, &'a S)>,
    },
}
impl<'a, S> Iterator for PathViewEntries<'a, S> {
    type Item = PathNodeView<'a, S>;
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Bfs {
                steps,
                states,
                next,
                leaf,
            } => {
                let (step, state) = if let Some((step, state)) = leaf.take() {
                    (step, Some(state))
                } else {
                    let index = next.take()? as usize;
                    (&steps[index], states.get(index).and_then(Option::as_ref))
                };
                *next = (step.parent != u32::MAX).then_some(step.parent);
                Some(PathNodeView {
                    node: step.node,
                    incoming_edge: (step.parent != u32::MAX).then_some(step.edge),
                    state,
                })
            }
            Self::Dfs {
                steps,
                states,
                next,
                terminal,
            } => {
                let (step, state) = if let Some(pair) = terminal.take() {
                    pair
                } else {
                    *next = next.checked_sub(1)?;
                    (&steps[*next], &states[*next])
                };
                Some(PathNodeView {
                    node: step.node,
                    incoming_edge: step.incoming_edge,
                    state: Some(state),
                })
            }
        }
    }
}
impl<'a, S> PathView<'a, S> {
    pub(crate) fn depth(&self) -> usize {
        match self {
            Self::Bfs { depth, .. } => *depth,
            Self::Dfs {
                steps, terminal, ..
            } => steps.len() - 1 + usize::from(terminal.is_some()),
        }
    }
    pub(crate) fn state(&self) -> &'a S {
        match self {
            Self::Bfs { leaf_state, .. } => leaf_state,
            Self::Dfs {
                states, terminal, ..
            } => terminal
                .map(|(_, state)| state)
                .unwrap_or_else(|| states.last().expect("active state")),
        }
    }
    pub(crate) fn entries(&self) -> PathViewEntries<'a, S> {
        match self {
            Self::Bfs {
                steps,
                states,
                leaf,
                leaf_state,
                ..
            } => PathViewEntries::Bfs {
                steps,
                states,
                next: None,
                leaf: Some((leaf, leaf_state)),
            },
            Self::Dfs {
                steps,
                states,
                terminal,
            } => PathViewEntries::Dfs {
                steps,
                states,
                next: steps.len(),
                terminal: *terminal,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PathOrder(u8);

impl PathOrder {
    const ASCENDING: u8 = 1;
    const DESCENDING: u8 = 2;
    const INITIAL: Self = Self(Self::ASCENDING | Self::DESCENDING);

    #[inline]
    fn extend(self, previous: NodeIndex, next: NodeIndex) -> Self {
        // Equal nodes preserve both flags; a reversal clears a flag permanently.
        Self(
            self.0
                & ((u8::from(next >= previous) * Self::ASCENDING)
                    | (u8::from(next <= previous) * Self::DESCENDING)),
        )
    }

    #[inline]
    fn proves_absent(self, last: NodeIndex, node: NodeIndex) -> bool {
        // The last node bounds all earlier nodes on a monotone prefix.
        (self.0 & Self::ASCENDING != 0 && node > last)
            || (self.0 & Self::DESCENDING != 0 && node < last)
    }
}

#[derive(Debug, Clone, Copy)]
struct VisitFingerprint([u64; 4]);

impl VisitFingerprint {
    fn for_node(node: NodeIndex) -> Self {
        let mut fingerprint = Self([0; 4]);
        fingerprint.insert(node);
        fingerprint
    }

    #[inline]
    fn might_contain(&self, node: NodeIndex) -> bool {
        let [first, second] = visit_hashes(node);
        self.contains_bit(first) && self.contains_bit(second)
    }

    #[inline]
    fn insert(&mut self, node: NodeIndex) {
        for bit in visit_hashes(node) {
            self.0[bit / 64] |= 1 << (bit % 64);
        }
    }

    #[inline]
    fn contains_bit(&self, bit: usize) -> bool {
        self.0[bit / 64] & (1 << (bit % 64)) != 0
    }
}

#[inline]
fn visit_hashes(node: NodeIndex) -> [usize; 2] {
    [
        (node.0 & 0xff) as usize,
        (node.0.wrapping_mul(0x9e37_79b1) >> 24) as usize,
    ]
}

#[derive(Debug, Clone)]
pub(crate) struct RunConfig {
    pub(super) start_nodes: Vec<crate::NodeId>,
    pub(super) max_depth: usize,
    pub(super) max_paths: Option<usize>,
    pub(super) deadline: Deadline,
    strategy: TraversalStrategy,
    max_visits_per_node: usize,
    max_visits_per_cycle: Option<usize>,
    pub(super) intermediate_states: bool,
    pub(super) parallel: bool,
    progress: bool,
}

impl From<SearchOptions> for RunConfig {
    fn from(run: SearchOptions) -> Self {
        Self {
            start_nodes: run.start_nodes,
            max_depth: run.max_depth.unwrap_or(usize::MAX),
            max_paths: run.max_paths,
            deadline: Deadline::start(run.timeout),
            strategy: run.strategy,
            max_visits_per_node: run.max_visits_per_node,
            max_visits_per_cycle: run.max_visits_per_cycle,
            intermediate_states: run.intermediate_states,
            parallel: run.parallel,
            progress: run.progress,
        }
    }
}

struct DfsFrame {
    next_edge: usize,
    edge_count: usize,
}

#[derive(Default)]
struct SparseVisits(VisitCounts);

impl SparseVisits {
    #[inline]
    fn count(&self, node: NodeIndex) -> usize {
        self.0.get(&node).copied().unwrap_or(0)
    }

    #[inline]
    fn increment(&mut self, node: NodeIndex) {
        *self.0.entry(node).or_insert(0) += 1;
    }

    #[inline]
    fn decrement(&mut self, node: NodeIndex) {
        let Entry::Occupied(mut count) = self.0.entry(node) else {
            panic!("active path node is counted");
        };
        if *count.get() == 1 {
            count.remove();
        } else {
            *count.get_mut() -= 1;
        }
    }
}

struct EdgeEval<S> {
    edge: EdgeIndex,
    dest: NodeIndex,
    state: S,
    action: Action,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Action {
    Continue,
    Yield,
    Complete,
}

impl Action {
    pub(crate) fn emits(self) -> bool {
        self != Self::Continue
    }
}

pub(crate) mod cursor;

pub(super) fn search<A>(adapter: &A, run: RunConfig) -> Result<SearchOutput<A::Path>>
where
    A: SearchAdapter + Sync,
    A::State: Send + Sync + Clone,
    A::Path: Send,
    A::Cache: Send,
{
    if !run.parallel {
        return search_serial(adapter, run);
    }
    let mut cursor = cursor::GraphCursor::new(run)?;
    let mut paths = Vec::new();
    while let Some(batch) = cursor.next_batch(adapter, 1024)? {
        paths.extend(batch);
    }
    Ok(SearchOutput {
        paths,
        stats: cursor.stats(),
    })
}
pub(super) fn search_serial<A: SearchAdapter>(
    adapter: &A,
    run: RunConfig,
) -> Result<SearchOutput<A::Path>> {
    let mut cursor = cursor::SerialCursor::new(run)?;
    let mut paths = Vec::new();
    cursor.drain(adapter, &mut paths)?;
    Ok(SearchOutput {
        paths,
        stats: cursor.stats(),
    })
}

/// Reconstructs one path, projecting its arena entries from end to start.
pub(super) fn collect_path<S, N, E>(
    path: &PathView<S>,
    mut project: impl FnMut(&PathNodeView<S>) -> Result<(N, Option<E>)>,
) -> Result<(Vec<N>, Vec<E>)> {
    let mut nodes = Vec::with_capacity(path.depth() + 1);
    let mut edges = Vec::with_capacity(path.depth());
    for entry in path.entries() {
        let (node, edge) = project(&entry)?;
        nodes.push(node);
        if let Some(edge) = edge {
            edges.push(edge);
        }
    }
    nodes.reverse();
    edges.reverse();
    Ok((nodes, edges))
}

fn should_parallelize_dfs(cfg: &RunConfig) -> bool {
    cfg.max_paths.is_none_or(|max| max >= MIN_PAR_DFS_PATHS)
        && cfg.start_nodes.len() >= rayon::current_num_threads()
}

/// Test a newly closed simple cycle without retaining cycle state per path.
#[cold]
fn exceeds_cycle_limit_view<S>(
    path: &PathView<S>,
    edge: EdgeIndex,
    destination: NodeIndex,
    limit: usize,
    deadline: Deadline,
) -> Result<bool> {
    // The nearest earlier destination defines the closed walk. If an interior
    // node repeats, the walk is not a simple cycle and is not counted.
    let mut nodes = std::collections::HashSet::new();
    let mut cycle = Vec::new();
    let mut found = false;
    for entry in path.entries() {
        deadline.check_every(cycle.len())?;
        if entry.node == destination {
            found = true;
            break;
        }
        if !nodes.insert(entry.node) {
            return Ok(false);
        }
        let Some(edge) = entry.incoming_edge else {
            return Ok(false);
        };
        cycle.push(edge);
    }
    if !found {
        return Ok(false);
    }
    if limit == 0 {
        return Ok(true);
    }
    cycle.reverse();
    cycle.push(edge);
    let mut history = Vec::with_capacity(path.depth() + 1);
    for entry in path.entries() {
        deadline.check_every(history.len())?;
        let Some(edge) = entry.incoming_edge else {
            break;
        };
        history.push(edge);
    }
    history.reverse();
    history.push(edge);

    // Count matching rotations greedily from the start of the path. Overlapping
    // rotations of a single traversal do not count as additional completions.
    let mut count = 0;
    let mut previous_end = 0;
    for start in 0..=history.len() - cycle.len() {
        deadline.check_every(start)?;
        if start < previous_end {
            continue;
        }
        let candidate = &history[start..start + cycle.len()];
        let Some(offset) = cycle.iter().position(|&id| id == candidate[0]) else {
            continue;
        };
        let mut same_cycle = true;
        for (i, &id) in candidate.iter().enumerate() {
            deadline.check_every(i)?;
            if id != cycle[(offset + i) % cycle.len()] {
                same_cycle = false;
                break;
            }
        }
        if same_cycle {
            count += 1;
            if count > limit {
                return Ok(true);
            }
            previous_end = start + cycle.len();
        }
    }
    Ok(false)
}

fn merge_stats(into: &mut SearchStats, from: SearchStats) {
    merge_stats_since(into, from, SearchStats::default());
}

fn merge_stats_since(into: &mut SearchStats, from: SearchStats, before: SearchStats) {
    into.start_nodes += from.start_nodes - before.start_nodes;
    into.path_entries += from.path_entries - before.path_entries;
    into.evaluated_edges += from.evaluated_edges - before.evaluated_edges;
    into.parallel_edges += from.parallel_edges - before.parallel_edges;
    into.accepted_edges += from.accepted_edges - before.accepted_edges;
    into.rejected_edges += from.rejected_edges - before.rejected_edges;
    into.skipped_revisits += from.skipped_revisits - before.skipped_revisits;
    into.stopped_paths += from.stopped_paths - before.stopped_paths;
    into.max_depth = into.max_depth.max(from.max_depth);
}
