//! Resumable traversal state. Adapters are borrowed only while advancing a cursor.
use super::*;
mod dfs_stack;
use dfs_stack::DfsStack;

const WORK_QUANTUM: usize = 8192;
const DFS_SCAN_DEPTH: usize = 24;

pub(crate) struct Cursor<S, C> {
    cfg: RunConfig,
    dfs: DfsStack<S>,
    frames: Vec<DfsFrame>,
    pending_dfs: Option<NodeIndex>,
    progress: Option<Progress>,
    next_start: usize,
    cache: Option<C>,
    emitted: usize,
    initialized: bool,
    done: bool,
    pub(crate) stats: SearchStats,
}

impl<S: Clone, C> Cursor<S, C> {
    pub(crate) fn new(run: RunConfig) -> Result<Self> {
        if run.max_visits_per_node == 0 {
            bail!("max_visits_per_node must be at least 1");
        }
        let progress = Some(Progress::new(run.progress));
        Ok(Self {
            cfg: run,
            dfs: DfsStack::default(),
            frames: Vec::new(),
            pending_dfs: None,
            progress,
            next_start: 0,
            cache: None,
            emitted: 0,
            initialized: false,
            done: false,
            stats: SearchStats::default(),
        })
    }
    pub(crate) fn close(&mut self) {
        if let Some(progress) = self.progress.take() {
            progress.finish(&self.stats);
        }
        self.done = true;
        self.dfs = DfsStack::default();
        self.frames = Vec::new();
        self.pending_dfs = None;
        self.cache = None;
        self.cfg.start_nodes = Vec::new();
    }
    fn initialize<A: SearchAdapter<State = S, Cache = C>>(&mut self, adapter: &A) -> Result<()> {
        if self.initialized {
            return Ok(());
        }
        self.initialized = true;
        self.cache = Some(adapter.make_cache());
        if self.cfg.max_paths == Some(0) || self.cfg.start_nodes.is_empty() {
            self.done = true;
            return Ok(());
        }
        if self.cfg.deadline.enabled() && self.cfg.max_depth > 0 {
            adapter.prepare(self.cfg.deadline)?;
        }
        Ok(())
    }
    fn start<A: SearchAdapter<State = S, Cache = C>>(&mut self, adapter: &A) -> Result<bool> {
        let Some(external) = self.cfg.start_nodes.get(self.next_start) else {
            return Ok(false);
        };
        let node = adapter
            .resolve_node(*external)?
            .with_context(|| format!("unknown start node {external}"))?;
        self.next_start += 1;
        self.dfs.push(
            DfsStep {
                node,
                incoming_edge: None,
            },
            adapter.initial_state(node)?,
        );
        if self.cfg.max_depth > 0 {
            adapter.prefetch_outgoing(&[node])?;
        }
        self.frames.push(DfsFrame {
            next_edge: 0,
            edge_count: if self.cfg.max_depth == 0 {
                0
            } else {
                adapter.out_degree(node)?
            },
        });
        self.stats.start_nodes += 1;
        self.stats.path_entries += 1;
        Ok(true)
    }
    /// May return an empty work chunk; public next_batch skips these.
    fn advance<A: SearchAdapter<State = S, Cache = C>>(
        &mut self,
        adapter: &A,
        limit: usize,
        paths: &mut Vec<A::Path>,
    ) -> Result<()> {
        let deadline = self.cfg.deadline;
        deadline.check()?;
        self.initialize(adapter)?;
        let limit = self.batch_limit(limit);
        if !self.done {
            if deadline.enabled() {
                self.advance_dfs::<_, true>(adapter, limit, paths)?;
            } else {
                self.advance_dfs::<_, false>(adapter, limit, paths)?;
            }
        };
        deadline.check()?;
        if self.at_limit() {
            self.done = true;
        }
        if let Some(progress) = &mut self.progress {
            progress.tick(&self.stats);
        }
        Ok(())
    }
    fn at_limit(&self) -> bool {
        self.cfg.max_paths.is_some_and(|n| self.emitted >= n)
    }
    fn batch_limit(&self, requested: usize) -> usize {
        self.cfg.max_paths.map_or(requested, |max| {
            requested.min(max.saturating_sub(self.emitted))
        })
    }
    fn advance_dfs<A: SearchAdapter<State = S, Cache = C>, const TIMED: bool>(
        &mut self,
        adapter: &A,
        limit: usize,
        paths: &mut Vec<A::Path>,
    ) -> Result<()> {
        let end_count = paths.len().saturating_add(limit);
        let mut work = 0;
        let mut checkpoint = if TIMED { 1 } else { WORK_QUANTUM };
        while work < WORK_QUANTUM && paths.len() < end_count {
            if TIMED && work == checkpoint {
                self.cfg.deadline.check()?;
                checkpoint = WORK_QUANTUM.min(work + Deadline::POLL_INTERVAL);
            }
            if self.frames.is_empty() && !self.start(adapter)? {
                self.done = true;
                break;
            }
            if let Some(node) = self.pending_dfs.take() {
                adapter.prefetch_outgoing(&[node])?;
                self.frames.last_mut().expect("active frame").edge_count =
                    adapter.out_degree(node)?;
            }
            let frame = self.frames.last().expect("active frame");
            if frame.next_edge == frame.edge_count {
                self.frames.pop();
                self.dfs.pop();
                work += 1;
                continue;
            }
            let start = frame.next_edge;
            let end = frame.edge_count.min(start + (checkpoint - work));
            let node = self.dfs.steps.last().expect("active step").node;
            let mut accepted = None;
            let mut consumed = 0;
            adapter.for_each_range(node, start, end, |edge, dest| {
                consumed += 1;
                if !self.dfs.can_visit(dest, self.cfg.max_visits_per_node) {
                    self.stats.skipped_revisits += 1;
                    return Ok(true);
                }
                if let Some(limit) = self.cfg.max_visits_per_cycle
                    && self.dfs.might_have_visited(dest)
                    && exceeds_cycle_limit_view(
                        &PathView::Dfs {
                            steps: &self.dfs.steps,
                            states: &self.dfs.states,
                            terminal: None,
                        },
                        edge,
                        dest,
                        limit,
                        self.cfg.deadline,
                    )?
                {
                    self.stats.skipped_revisits += 1;
                    return Ok(true);
                }
                self.stats.evaluated_edges += 1;
                let depth = self.dfs.steps.len();
                let Some((state, action)) = adapter.eval_edge(
                    Candidate {
                        src: node,
                        edge,
                        dest,
                        depth,
                    },
                    self.dfs.states.last().expect("active state"),
                    self.cache.as_ref().expect("initialized cache"),
                )?
                else {
                    self.stats.rejected_edges += 1;
                    return Ok(true);
                };
                self.stats.accepted_edges += 1;
                self.stats.path_entries += 1;
                self.stats.max_depth = self.stats.max_depth.max(depth);
                let continue_path = action != Action::Complete && depth < self.cfg.max_depth;
                let step = DfsStep {
                    node: dest,
                    incoming_edge: Some(edge),
                };
                if action.emits() {
                    let view = PathView::Dfs {
                        steps: &self.dfs.steps,
                        states: &self.dfs.states,
                        terminal: Some((&step, &state)),
                    };
                    paths.push(adapter.materialize(&view, self.cfg.intermediate_states)?);
                    self.emitted += 1;
                    if action == Action::Complete {
                        self.stats.stopped_paths += 1;
                    }
                }
                if continue_path {
                    self.dfs.push(step, state);
                    accepted = Some(dest);
                }
                Ok(accepted.is_none() && paths.len() < end_count)
            })?;
            work += consumed;
            self.frames.last_mut().expect("active frame").next_edge += consumed;
            if let Some(dest) = accepted {
                let edge_count = if paths.len() >= end_count {
                    self.pending_dfs = Some(dest);
                    0
                } else {
                    adapter.prefetch_outgoing(&[dest])?;
                    adapter.out_degree(dest)?
                };
                self.frames.push(DfsFrame {
                    next_edge: 0,
                    edge_count,
                });
            }
        }
        Ok(())
    }
}

/// Chooses storage once while keeping native streams independent of Send/Sync.
pub(crate) enum SerialCursor<S, C> {
    Bfs(CompactBfs<S, C>),
    Dfs(Cursor<S, C>),
}
impl<S: Clone, C> SerialCursor<S, C> {
    pub(crate) fn new(run: RunConfig) -> Result<Self> {
        match run.strategy {
            TraversalStrategy::BreadthFirst => Ok(Self::Bfs(CompactBfs::new(run)?)),
            TraversalStrategy::DepthFirst => Ok(Self::Dfs(Cursor::new(run)?)),
        }
    }
    pub(crate) fn stats(&self) -> SearchStats {
        match self {
            Self::Bfs(c) => c.stats,
            Self::Dfs(c) => c.stats,
        }
    }
    pub(crate) fn close(&mut self) {
        match self {
            Self::Bfs(c) => c.close(),
            Self::Dfs(c) => c.close(),
        }
    }
    fn done(&self) -> bool {
        match self {
            Self::Bfs(c) => c.done,
            Self::Dfs(c) => c.done,
        }
    }
    fn advance<A: SearchAdapter<State = S, Cache = C>>(
        &mut self,
        adapter: &A,
        size: usize,
        paths: &mut Vec<A::Path>,
    ) -> Result<()> {
        match self {
            Self::Bfs(c) => c.advance_chunk(adapter, size, paths),
            Self::Dfs(c) => c.advance(adapter, size, paths),
        }
    }
    pub(crate) fn drain<A: SearchAdapter<State = S, Cache = C>>(
        &mut self,
        adapter: &A,
        paths: &mut Vec<A::Path>,
    ) -> Result<()> {
        let result = (|| {
            while !self.done() {
                self.advance(adapter, usize::MAX, paths)?;
            }
            Ok(())
        })();
        self.close();
        result
    }
    pub(crate) fn next_batch<A: SearchAdapter<State = S, Cache = C>>(
        &mut self,
        adapter: &A,
        size: usize,
    ) -> Result<Option<Vec<A::Path>>> {
        if size == 0 {
            self.close();
            bail!("batch_size must be at least 1");
        }
        let result = (|| {
            loop {
                if self.done() {
                    return Ok(None);
                }
                let mut paths = Vec::new();
                self.advance(adapter, size, &mut paths)?;
                if !paths.is_empty() {
                    return Ok(Some(paths));
                }
            }
        })();
        if result.is_err() || self.done() {
            self.close();
        }
        result
    }
}

mod compact_bfs;
pub(crate) use compact_bfs::CompactBfs;
use compact_bfs::{Active, eval_compact_edge};
mod parallel;
pub(crate) use parallel::GraphCursor;
