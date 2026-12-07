use std::collections::{HashMap, VecDeque, hash_map::Entry};

use anyhow::{Context, Result, bail};
use rayon::prelude::*;

use crate::{
    graph::{EdgeIndex, GraphId, NodeIndex},
    traversal::{
        SearchOptions, SearchStats, config::TraversalStrategy, progress::Progress,
        timeout::Deadline,
    },
};

const MIN_PAR_FRONTIER: usize = 512;
const MIN_PAR_EDGES: usize = 8_192;
const MIN_PAR_DFS_PATHS: usize = 64;

type VisitCounts = HashMap<NodeIndex, usize>;
type InitArena<S> = (Vec<PathEntry<S>>, VecDeque<usize>, SearchStats);

pub(crate) struct SearchOutput<P> {
    pub(crate) paths: Vec<P>,
    pub(crate) stats: SearchStats,
}

pub(crate) trait SearchAdapter {
    type State: Clone;
    type Path;
    type Cache;

    fn node_index(&self, external: GraphId<'_>) -> Result<Option<NodeIndex>>;
    fn resolve_node(&self, node: crate::NodeRef<'_>) -> Result<Option<NodeIndex>> {
        match node {
            crate::NodeRef::Id(id) => self.node_index(id),
            crate::NodeRef::Index(index) => Ok(self
                .dense_node_count()
                .is_none_or(|count| usize::from(index) < count)
                .then_some(index)),
        }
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
        arena: &[PathEntry<Self::State>],
        path: usize,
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

#[derive(Debug, Clone)]
pub(crate) struct PathEntry<S> {
    pub(crate) node: NodeIndex,
    pub(crate) incoming_edge: Option<EdgeIndex>,
    pub(crate) parent: Option<usize>,
    pub(crate) depth: usize,
    state: Option<S>,
    visits: VisitFingerprint,
}

impl<S> PathEntry<S> {
    pub(crate) fn state(&self) -> &S {
        self.state
            .as_ref()
            .expect("active path or requested history")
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
    pub(super) start_nodes: Vec<crate::NodeRef<'static>>,
    max_depth: usize,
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
    let mut cursor = cursor::Cursor::new(run)?;
    let mut paths = Vec::new();
    while let Some(batch) = cursor.next_batch(adapter, 1024)? {
        paths.extend(batch);
    }
    Ok(SearchOutput {
        paths,
        stats: cursor.stats,
    })
}

fn initial_arena<A>(adapter: &A, cfg: &RunConfig) -> Result<InitArena<A::State>>
where
    A: SearchAdapter,
{
    let mut arena = Vec::with_capacity(cfg.start_nodes.len());
    let mut frontier = VecDeque::with_capacity(cfg.start_nodes.len());
    let mut stats = SearchStats::default();

    for (i, external) in cfg.start_nodes.iter().enumerate() {
        cfg.deadline.check_every(i)?;
        let node = adapter
            .resolve_node(external.as_ref())?
            .with_context(|| format!("unknown start node {external}"))?;
        frontier.push_back(arena.len());
        arena.push(PathEntry {
            node,
            incoming_edge: None,
            parent: None,
            depth: 0,
            state: Some(adapter.initial_state(node)?),
            visits: VisitFingerprint::for_node(node),
        });
        stats.start_nodes += 1;
        stats.path_entries += 1;
    }

    Ok((arena, frontier, stats))
}

fn eval_arena_edge<A>(
    adapter: &A,
    arena: &[PathEntry<A::State>],
    parent: usize,
    candidate: (EdgeIndex, NodeIndex),
    cfg: &RunConfig,
    stats: &mut SearchStats,
    cache: &A::Cache,
) -> Result<Option<EdgeEval<A::State>>>
where
    A: SearchAdapter,
{
    let (edge, dest) = candidate;
    if !can_visit_arena(arena, parent, dest, cfg.max_visits_per_node)
        || match cfg.max_visits_per_cycle {
            Some(limit) => exceeds_cycle_limit(arena, parent, edge, dest, limit, cfg.deadline)?,
            None => false,
        }
    {
        stats.skipped_revisits += 1;
        return Ok(None);
    }

    stats.evaluated_edges += 1;
    let src = arena[parent].node;
    let candidate = Candidate {
        src,
        edge,
        dest,
        depth: arena[parent].depth + 1,
    };
    let Some((state, action)) = adapter.eval_edge(candidate, arena[parent].state(), cache)? else {
        stats.rejected_edges += 1;
        return Ok(None);
    };

    Ok(Some(EdgeEval {
        edge,
        dest,
        state,
        action,
    }))
}

/// Reconstructs one path, projecting its arena entries from end to start.
pub(super) fn collect_path<S, N, E>(
    arena: &[PathEntry<S>],
    mut path: usize,
    mut project: impl FnMut(&PathEntry<S>) -> Result<(N, Option<E>)>,
) -> Result<(Vec<N>, Vec<E>)> {
    let mut nodes = Vec::with_capacity(arena[path].depth + 1);
    let mut edges = Vec::with_capacity(arena[path].depth);
    loop {
        let entry = &arena[path];
        let (node, edge) = project(entry)?;
        nodes.push(node);
        edges.extend(edge);
        match entry.parent {
            Some(parent) => path = parent,
            None => break,
        }
    }
    nodes.reverse();
    edges.reverse();
    Ok((nodes, edges))
}

fn child_entry<S>(arena: &[PathEntry<S>], parent: usize, edge: EdgeEval<S>) -> PathEntry<S> {
    let mut visits = arena[parent].visits;
    visits.insert(edge.dest);
    PathEntry {
        node: edge.dest,
        incoming_edge: Some(edge.edge),
        parent: Some(parent),
        depth: arena[parent].depth + 1,
        state: Some(edge.state),
        visits,
    }
}

fn should_parallelize_dfs(cfg: &RunConfig) -> bool {
    cfg.max_paths.is_none_or(|max| max >= MIN_PAR_DFS_PATHS)
        && cfg.start_nodes.len() >= rayon::current_num_threads()
}

fn can_visit_arena<S>(
    arena: &[PathEntry<S>],
    mut path: usize,
    node: NodeIndex,
    max_visits: usize,
) -> bool {
    if !arena[path].visits.might_contain(node) {
        return true;
    }

    let mut visits = 0usize;
    loop {
        if arena[path].node == node {
            visits += 1;
            if visits >= max_visits {
                return false;
            }
        }
        match arena[path].parent {
            Some(parent) => path = parent,
            None => return true,
        }
    }
}

/// Test the newly closed simple cycle without storing per-path cycle state.
/// The disabled path does not call this function or allocate extra memory.
#[cold]
#[inline(never)]
fn exceeds_cycle_limit<S>(
    arena: &[PathEntry<S>],
    parent: usize,
    edge: EdgeIndex,
    destination: NodeIndex,
    limit: usize,
    deadline: Deadline,
) -> Result<bool> {
    if !arena[parent].visits.might_contain(destination) {
        return Ok(false);
    }

    // The nearest earlier destination defines the closed walk. If an interior
    // node repeats, the walk is not a simple cycle and is not counted.
    let mut cursor = parent;
    let mut nodes = std::collections::HashSet::new();
    let mut cycle = Vec::new();
    loop {
        deadline.check_every(cycle.len())?;
        let entry = &arena[cursor];
        if entry.node == destination {
            break;
        }
        if !nodes.insert(entry.node) {
            return Ok(false);
        }
        let Some(previous) = entry.parent else {
            return Ok(false);
        };
        cycle.push(
            entry
                .incoming_edge
                .expect("non-root path entry has an edge"),
        );
        cursor = previous;
    }
    if limit == 0 {
        return Ok(true);
    }
    cycle.reverse();
    cycle.push(edge);

    let mut history = Vec::with_capacity(arena[parent].depth + 1);
    let mut cursor = parent;
    loop {
        deadline.check_every(history.len())?;
        let entry = &arena[cursor];
        let Some(previous) = entry.parent else { break };
        history.push(
            entry
                .incoming_edge
                .expect("non-root path entry has an edge"),
        );
        cursor = previous;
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
    into.materialized_node_payloads +=
        from.materialized_node_payloads - before.materialized_node_payloads;
    into.materialized_edge_payloads +=
        from.materialized_edge_payloads - before.materialized_edge_payloads;
    into.lazy_payload_read_calls += from.lazy_payload_read_calls - before.lazy_payload_read_calls;
    into.lazy_payload_requested_rows +=
        from.lazy_payload_requested_rows - before.lazy_payload_requested_rows;
    into.lazy_payload_selected_rows +=
        from.lazy_payload_selected_rows - before.lazy_payload_selected_rows;
    into.lazy_payload_row_groups += from.lazy_payload_row_groups - before.lazy_payload_row_groups;
}
