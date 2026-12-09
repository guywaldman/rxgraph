use super::*;
type EvaluatedEdge<S> = (usize, EdgeEval<S>);
type EvaluatedChunk<S> = (Vec<EvaluatedEdge<S>>, SearchStats);
const SMALL_PATH_REQUEST: usize = 8;
const EARLY_PATH_PROBE: usize = 64;

/// Parallel DFS keeps one active stack and scratch cache per worker across pulls.
pub(crate) struct ParallelDfs<S, C> {
    workers: Vec<Cursor<S, C>>,
    max_paths: Option<usize>,
    emitted: usize,
    stats: SearchStats,
    progress: Option<Progress>,
}
impl<S: Clone, C> ParallelDfs<S, C> {
    fn new(mut run: RunConfig) -> Result<Self> {
        let max_paths = run.max_paths;
        let progress = Some(Progress::new(run.progress));
        let starts = std::mem::take(&mut run.start_nodes);
        let count = rayon::current_num_threads().min(starts.len()).max(1);
        run.max_paths = None;
        run.parallel = false;
        run.progress = false;
        let mut workers = (0..count)
            .map(|_| Cursor::new(run.clone()))
            .collect::<Result<Vec<_>>>()?;
        for (i, start) in starts.into_iter().enumerate() {
            workers[i % count].cfg.start_nodes.push(start);
        }
        Ok(Self {
            workers,
            max_paths,
            emitted: 0,
            stats: SearchStats::default(),
            progress,
        })
    }
    fn next_batch<A>(&mut self, adapter: &A, size: usize) -> Result<Option<Vec<A::Path>>>
    where
        A: SearchAdapter<State = S, Cache = C> + Sync,
        S: Send + Sync,
        C: Send,
        A::Path: Send,
    {
        loop {
            let remaining = self
                .max_paths
                .map_or(size, |n| n.saturating_sub(self.emitted).min(size));
            if remaining == 0 {
                return Ok(None);
            }
            let paths = if remaining == 1 {
                // The first active worker would receive the only nonzero quota.
                let Some(worker) = self.workers.iter_mut().find(|w| !w.done) else {
                    return Ok(None);
                };
                let before = worker.stats;
                let mut paths = Vec::new();
                let result = worker
                    .advance(adapter, remaining, &mut paths)
                    .map(|()| paths);
                merge_stats_since(&mut self.stats, worker.stats, before);
                result
            } else {
                let active = self.workers.iter().filter(|w| !w.done).count();
                if active == 0 {
                    return Ok(None);
                }
                let jobs = self
                    .workers
                    .iter_mut()
                    .filter(|w| !w.done)
                    .take(remaining)
                    .enumerate()
                    .map(|(index, worker)| {
                        let quota = remaining / active + usize::from(index < remaining % active);
                        (worker, quota)
                    })
                    .collect::<Vec<_>>();
                let results = jobs
                    .into_par_iter()
                    .map(|(worker, quota)| {
                        let before = worker.stats.evaluated_edges;
                        let mut paths = Vec::new();
                        let result = worker.advance(adapter, quota, &mut paths).map(|()| paths);
                        worker.stats.parallel_edges += worker.stats.evaluated_edges - before;
                        result
                    })
                    .collect::<Result<Vec<_>>>();
                self.stats = SearchStats::default();
                for worker in &self.workers {
                    merge_stats(&mut self.stats, worker.stats);
                }
                results.map(|results| results.into_iter().flatten().collect::<Vec<_>>())
            };
            if let Some(progress) = &mut self.progress {
                progress.tick(&self.stats);
            }
            let paths = paths?;
            self.emitted += paths.len();
            if !paths.is_empty() {
                return Ok(Some(paths));
            }
        }
    }
}

pub(crate) enum GraphCursor<S, C> {
    Serial(SerialCursor<S, C>),
    ParallelDfs(ParallelDfs<S, C>),
    ParallelBfs(ParallelBfs<S, C>),
}
impl<S: Clone, C> GraphCursor<S, C> {
    pub(crate) fn new(run: RunConfig) -> Result<Self> {
        if run.max_visits_per_node == 0 {
            bail!("max_visits_per_node must be at least 1");
        }
        if run.parallel
            && matches!(run.strategy, TraversalStrategy::DepthFirst)
            && should_parallelize_dfs(&run)
        {
            Ok(Self::ParallelDfs(ParallelDfs::new(run)?))
        } else if run.parallel && matches!(run.strategy, TraversalStrategy::BreadthFirst) {
            Ok(Self::ParallelBfs(ParallelBfs {
                cursor: CompactBfs::new(run)?,
                pending: VecDeque::new(),
                expanded: Vec::new(),
                partial: None,
                jobs: Vec::new(),
                caches: Vec::new(),
                probed_depth: None,
            }))
        } else {
            Ok(Self::Serial(SerialCursor::new(run)?))
        }
    }
    pub(crate) fn stats(&self) -> SearchStats {
        match self {
            Self::Serial(c) => c.stats(),
            Self::ParallelDfs(c) => c.stats,
            Self::ParallelBfs(c) => c.cursor.stats,
        }
    }
    pub(crate) fn close(&mut self) {
        match self {
            Self::Serial(c) => c.close(),
            Self::ParallelDfs(c) => {
                c.workers = Vec::new();
                if let Some(progress) = c.progress.take() {
                    progress.finish(&c.stats);
                }
            }
            Self::ParallelBfs(c) => {
                c.cursor.close();
                c.pending = VecDeque::new();
                c.expanded = Vec::new();
                c.jobs = Vec::new();
                c.caches = Vec::new();
            }
        }
    }
    pub(crate) fn next_batch<A>(&mut self, adapter: &A, size: usize) -> Result<Option<Vec<A::Path>>>
    where
        A: SearchAdapter<State = S, Cache = C> + Sync,
        S: Send + Sync,
        C: Send,
        A::Path: Send,
    {
        if size == 0 {
            self.close();
            bail!("batch_size must be at least 1");
        }
        let result = match self {
            Self::Serial(c) => c.next_batch(adapter, size),
            Self::ParallelDfs(c) => c.next_batch(adapter, size),
            Self::ParallelBfs(c) if c.cursor.cfg.deadline.enabled() => {
                c.next_batch::<_, true>(adapter, size)
            }
            Self::ParallelBfs(c) => c.next_batch::<_, false>(adapter, size),
        };
        if result.is_err() || matches!(result, Ok(None)) {
            self.close();
        }
        result
    }
}

pub(crate) struct ParallelBfs<S, C> {
    cursor: CompactBfs<S, C>,
    // Drain worker-owned buffers in frontier order across pulls.
    pending: VecDeque<std::vec::IntoIter<EvaluatedEdge<S>>>,
    /// Evaluated parents retain their frontier references until the pending
    /// transitions are materialized or linked into the next frontier.
    expanded: Vec<Active<S>>,
    partial: Option<usize>,
    jobs: Vec<(usize, usize, usize)>,
    caches: Vec<C>,
    probed_depth: Option<usize>,
}

impl<S: Clone, C> ParallelBfs<S, C> {
    fn next_batch<A, const TIMED: bool>(
        &mut self,
        adapter: &A,
        size: usize,
    ) -> Result<Option<Vec<A::Path>>>
    where
        A: SearchAdapter<State = S, Cache = C> + Sync,
        S: Send + Sync,
        C: Send,
        A::Path: Send,
    {
        if self.cursor.done {
            return Ok(None);
        }
        let deadline = if TIMED {
            self.cursor.cfg.deadline
        } else {
            Deadline::NONE
        };
        deadline.check()?;
        self.cursor.initialize(adapter)?;
        let c = &mut self.cursor;
        let size = c.batch_limit(size);
        let mut paths = Vec::new();
        loop {
            deadline.check()?;
            if c.done || size == 0 {
                c.done = true;
                break;
            }
            while let Some(chunk) = self.pending.front_mut() {
                for (i, (parent, edge)) in chunk.by_ref().enumerate() {
                    deadline.check_every(i)?;
                    if let Some(child) =
                        c.accept(adapter, &self.expanded[parent], edge, &mut paths)?
                    {
                        c.frontier.push_back(child);
                    }
                    if paths.len() >= size {
                        break;
                    }
                }
                if chunk.as_slice().is_empty() {
                    self.pending.pop_front();
                }
                if paths.len() >= size {
                    break;
                }
            }
            if self.pending.is_empty() {
                let partial = self.partial.take();
                for (index, parent) in self.expanded.drain(..).enumerate() {
                    if partial == Some(index) {
                        c.current = Some(parent);
                    } else {
                        let slot = parent.slot;
                        drop(parent);
                        c.arena.release(slot);
                    }
                }
            }
            if !paths.is_empty() {
                break;
            }
            let Some(first) = c.current.as_ref().or_else(|| c.frontier.front()) else {
                c.done = true;
                break;
            };
            let depth = first.depth;
            if depth >= c.cfg.max_depth {
                c.done = true;
                break;
            }
            let frontier_count = c.frontier.len() + usize::from(c.current.is_some());
            let mut frontier_edges = 0;
            if frontier_count < MIN_PAR_FRONTIER {
                for parent in c.current.iter().chain(c.frontier.iter()) {
                    if parent.depth != depth || frontier_edges >= MIN_PAR_EDGES {
                        break;
                    }
                    frontier_edges +=
                        adapter.out_degree(c.arena.steps[parent.slot as usize].node)?;
                }
            }
            let small = frontier_count < MIN_PAR_FRONTIER && frontier_edges < MIN_PAR_EDGES;
            let probe = !small && size <= SMALL_PATH_REQUEST && self.probed_depth != Some(depth);
            if small || probe {
                let work_limit = if probe {
                    self.probed_depth = Some(depth);
                    EARLY_PATH_PROBE
                } else {
                    WORK_QUANTUM
                };
                c.advance::<_, TIMED>(adapter, size, work_limit, &mut paths)?;
                if let Some(progress) = &mut c.progress {
                    progress.tick(&c.stats);
                }
                if !paths.is_empty() {
                    break;
                }
                continue;
            }
            c.prefetched = 0;
            self.jobs.clear();
            if adapter.prefetches_outgoing() {
                let nodes = c
                    .current
                    .iter()
                    .chain(c.frontier.iter())
                    .take(WORK_QUANTUM)
                    .take_while(|p| p.depth == depth)
                    .map(|p| c.arena.steps[p.slot as usize].node)
                    .collect::<Vec<_>>();
                adapter.prefetch_outgoing(&nodes)?;
            }
            let mut edge_total = 0;
            let release_states =
                !c.cfg.intermediate_states && adapter.can_release_expanded_states();
            let threads = rayon::current_num_threads();
            let mut job_size = WORK_QUANTUM.div_ceil(threads);
            if TIMED {
                job_size = job_size.min(Deadline::POLL_INTERVAL);
            }
            while edge_total < WORK_QUANTUM && self.expanded.len() < WORK_QUANTUM {
                let Some(parent) = c.current.take().or_else(|| c.frontier.pop_front()) else {
                    break;
                };
                if parent.depth != depth {
                    c.current = Some(parent);
                    break;
                }
                let node = c.arena.steps[parent.slot as usize].node;
                let count = match c.count {
                    Some(count) => count,
                    None => {
                        let count = adapter.out_degree(node)?;
                        c.count = Some(count);
                        count
                    }
                };
                let index = self.expanded.len();
                self.expanded.push(parent);
                while c.edge < count && edge_total < WORK_QUANTUM {
                    let end = count.min(c.edge + (WORK_QUANTUM - edge_total).min(job_size));
                    self.jobs.push((index, c.edge, end));
                    edge_total += end - c.edge;
                    c.edge = end;
                }
                if c.edge == count {
                    deadline.check_every(self.expanded.len())?;
                    c.edge = 0;
                    c.count = None;
                } else {
                    self.partial = Some(index);
                    break;
                }
            }
            let parallel = edge_total >= MIN_PAR_EDGES || frontier_count >= MIN_PAR_FRONTIER;
            let evaluate =
                |jobs: &[(usize, usize, usize)], cache: &C| -> Result<EvaluatedChunk<S>> {
                    let mut stats = SearchStats::default();
                    let mut edges = Vec::new();
                    let mut work = Deadline::POLL_INTERVAL;
                    for &(parent, start, end) in jobs {
                        if TIMED {
                            if work >= Deadline::POLL_INTERVAL {
                                deadline.check()?;
                                work = 0;
                            }
                            work += end - start;
                        }
                        let active = &self.expanded[parent];
                        let node = c.arena.steps[active.slot as usize].node;
                        adapter.for_each_range(node, start, end, |edge, dest| {
                            if let Some(edge) = eval_compact_edge(
                                adapter,
                                &c.arena,
                                active,
                                (edge, dest),
                                &c.cfg,
                                &mut stats,
                                cache,
                            )? {
                                edges.push((parent, edge));
                            }
                            Ok(true)
                        })?;
                    }
                    if parallel {
                        stats.parallel_edges = stats.evaluated_edges;
                    }
                    Ok((edges, stats))
                };
            let results = if parallel {
                let mut chunks = Vec::with_capacity(threads);
                let per_worker = edge_total.div_ceil(threads);
                let mut chunk_start = 0;
                let mut assigned = 0;
                for (i, &(_, start, end)) in self.jobs.iter().enumerate() {
                    assigned += end - start;
                    if assigned >= (chunks.len() + 1) * per_worker {
                        chunks.push(&self.jobs[chunk_start..=i]);
                        chunk_start = i + 1;
                    }
                }
                if chunk_start < self.jobs.len() {
                    chunks.push(&self.jobs[chunk_start..]);
                }
                let count = chunks.len();
                self.caches
                    .resize_with(count.max(self.caches.len()), || adapter.make_cache());
                chunks
                    .into_par_iter()
                    .zip(self.caches[..count].par_iter_mut())
                    .map(|(jobs, cache)| evaluate(jobs, cache))
                    .collect::<Result<Vec<_>>>()?
            } else {
                vec![evaluate(
                    &self.jobs,
                    c.cache.as_ref().expect("initialized cache"),
                )?]
            };
            for (edges, stats) in results {
                if !edges.is_empty() {
                    self.pending.push_back(edges.into_iter());
                }
                merge_stats(&mut c.stats, stats);
            }
            if release_states {
                for (index, parent) in self.expanded.iter_mut().enumerate() {
                    if self.partial != Some(index) {
                        parent.state = None;
                    }
                }
            }
            if let Some(progress) = &mut c.progress {
                progress.tick(&c.stats);
            }
        }
        deadline.check()?;
        if c.at_limit() {
            c.done = true;
        }
        if paths.is_empty() {
            Ok(None)
        } else {
            Ok(Some(paths))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEPTH: NodeIndex = crate::NodeIndex(48);
    const FANOUT: usize = MIN_PAR_FRONTIER;

    // One continuing branch and one wide dead-end layer per depth.
    struct Branches {
        loops: bool,
        stop_at: NodeIndex,
    }

    impl SearchAdapter for Branches {
        type State = usize;
        type Path = Vec<(NodeIndex, usize)>;
        type Cache = ();

        fn node_index(&self, _: NodeId) -> Result<Option<NodeIndex>> {
            Ok(Some(crate::NodeIndex(0)))
        }
        fn initial_state(&self, _: NodeIndex) -> Result<usize> {
            Ok(0)
        }
        fn out_degree(&self, node: NodeIndex) -> Result<usize> {
            Ok(if node >= DEPTH {
                0
            } else if self.loops {
                1 + usize::from(matches!(node.0, 8 | 30))
            } else {
                FANOUT + 1
            })
        }
        fn for_each_range<F>(
            &self,
            node: NodeIndex,
            start: usize,
            end: usize,
            mut visit: F,
        ) -> Result<()>
        where
            F: FnMut(EdgeIndex, NodeIndex) -> Result<bool>,
        {
            for index in start..end {
                let dest = if index == 0 {
                    crate::NodeIndex(node.0 + 1)
                } else if self.loops {
                    node
                } else {
                    crate::NodeIndex(DEPTH.0 + index as u32)
                };
                let edge = crate::EdgeIndex(node.0 * (FANOUT + 1) as u32 + index as u32);
                if !visit(edge, dest)? {
                    break;
                }
            }
            Ok(())
        }
        fn make_cache(&self) {}
        fn eval_edge(
            &self,
            candidate: Candidate,
            state: &usize,
            _: &(),
        ) -> Result<Option<(usize, Action)>> {
            Ok(Some((
                state + 1,
                if candidate.dest == self.stop_at {
                    Action::Complete
                } else {
                    Action::Continue
                },
            )))
        }
        fn materialize(&self, path: &PathView<usize>, history: bool) -> Result<Self::Path> {
            assert!(history);
            let mut result = Vec::new();
            for entry in path.entries() {
                result.push((entry.node, *entry.state()));
            }
            result.reverse();
            Ok(result)
        }
    }

    #[test]
    fn serial_drain_matches_batches_across_result_limits() -> Result<()> {
        let adapter = Branches {
            loops: true,
            stop_at: crate::NodeIndex(1),
        };
        for strategy in [
            TraversalStrategy::DepthFirst,
            TraversalStrategy::BreadthFirst,
        ] {
            for max_paths in [Some(0), Some(1), Some(1023), Some(1024), Some(1025), None] {
                let run: RunConfig = SearchOptions {
                    start_nodes: vec![NodeId(0); 2050],
                    max_paths,
                    strategy,
                    parallel: false,
                    intermediate_states: true,
                    ..Default::default()
                }
                .into();
                let expected_len = max_paths.unwrap_or(2050);
                let eager = crate::traversal::engine::search_serial(&adapter, run.clone())?;
                assert_eq!(eager.paths.len(), expected_len);

                let mut batched = SerialCursor::new(run.clone())?;
                let mut batches = Vec::new();
                while let Some(batch) = batched.next_batch(&adapter, 1024)? {
                    batches.extend(batch);
                }
                assert_eq!(batches, eager.paths);

                let mut cursor = SerialCursor::new(run)?;
                let mut prefixed = vec![Vec::new()];
                cursor.advance(&adapter, 3, &mut prefixed)?;
                assert_eq!(prefixed.len(), 1 + expected_len.min(3));
                cursor.drain(&adapter, &mut prefixed)?;
                assert_eq!(&prefixed[1..], eager.paths);
            }
        }
        Ok(())
    }

    #[test]
    fn bfs_reuses_slots_for_finished_branches() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        pool.install(|| {
            for parallel in [false, true] {
                let run = SearchOptions {
                    start_nodes: vec![NodeId(0)],
                    strategy: TraversalStrategy::BreadthFirst,
                    parallel,
                    intermediate_states: true,
                    ..Default::default()
                };
                let mut cursor = GraphCursor::new(run.into())?;
                let paths = cursor
                    .next_batch(
                        &Branches {
                            loops: false,
                            stop_at: DEPTH,
                        },
                        1,
                    )?
                    .expect("spine reaches target");
                let expected = (0..=DEPTH.0)
                    .map(|node| (crate::NodeIndex(node), node as usize))
                    .collect::<Vec<_>>();
                assert_eq!(paths, vec![expected]);
                let (stats, slots) = match &cursor {
                    GraphCursor::Serial(SerialCursor::Bfs(bfs)) => {
                        (bfs.stats, bfs.allocated_slots())
                    }
                    GraphCursor::ParallelBfs(bfs) => {
                        (bfs.cursor.stats, bfs.cursor.allocated_slots())
                    }
                    _ => unreachable!(),
                };
                if parallel {
                    assert!(stats.parallel_edges > 0);
                }
                assert!(stats.path_entries > FANOUT * (usize::from(DEPTH) - 1));
                assert!(slots <= 2 * FANOUT + usize::from(DEPTH) + 1);
            }
            Ok(())
        })
    }

    #[test]
    fn dfs_tracks_repeated_nodes_across_the_scan_threshold() -> Result<()> {
        let run = SearchOptions {
            start_nodes: vec![NodeId(0)],
            max_visits_per_node: 2,
            strategy: TraversalStrategy::DepthFirst,
            parallel: false,
            intermediate_states: true,
            ..Default::default()
        };
        let mut cursor = GraphCursor::new(run.into())?;
        let adapter = Branches {
            loops: true,
            stop_at: DEPTH,
        };
        for (shallow_loop, deep_loop) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let mut expected = Vec::new();
            for node in 0..=DEPTH.0 {
                expected.push((crate::NodeIndex(node), expected.len()));
                if (shallow_loop && node == 8) || (deep_loop && node == 30) {
                    expected.push((crate::NodeIndex(node), expected.len()));
                }
            }
            assert_eq!(cursor.next_batch(&adapter, 1)?, Some(vec![expected]));
        }
        assert!(cursor.next_batch(&adapter, 1)?.is_none());
        assert_eq!(cursor.stats().skipped_revisits, 3);
        Ok(())
    }

    #[test]
    fn first_bfs_path_does_not_evaluate_a_full_parallel_batch() -> Result<()> {
        let run = SearchOptions {
            start_nodes: vec![NodeId(0); MIN_PAR_FRONTIER],
            max_paths: Some(1),
            strategy: TraversalStrategy::BreadthFirst,
            parallel: true,
            intermediate_states: true,
            ..Default::default()
        };
        let mut cursor = GraphCursor::new(run.into())?;
        let adapter = Branches {
            loops: false,
            stop_at: crate::NodeIndex(1),
        };
        assert_eq!(
            cursor.next_batch(&adapter, 1)?,
            Some(vec![vec![
                (crate::NodeIndex(0), 0),
                (crate::NodeIndex(1), 1)
            ]])
        );
        assert_eq!(cursor.stats().evaluated_edges, 1);
        assert!(cursor.next_batch(&adapter, 1)?.is_none());
        Ok(())
    }

    #[test]
    fn single_path_dfs_pull_keeps_worker_progress_and_stats() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        pool.install(|| {
            let run = SearchOptions {
                start_nodes: vec![NodeId(0); 3],
                strategy: TraversalStrategy::DepthFirst,
                parallel: true,
                intermediate_states: true,
                ..Default::default()
            };
            let mut cursor = GraphCursor::new(run.into())?;
            let adapter = Branches {
                loops: false,
                stop_at: crate::NodeIndex(1),
            };
            let path = vec![(crate::NodeIndex(0), 0), (crate::NodeIndex(1), 1)];
            assert_eq!(
                cursor.next_batch(&adapter, 2)?,
                Some(vec![path.clone(), path.clone()])
            );
            assert_eq!(cursor.stats().parallel_edges, 2);
            assert_eq!(cursor.next_batch(&adapter, 1)?, Some(vec![path]));
            assert!(cursor.next_batch(&adapter, 1)?.is_none());
            let stats = cursor.stats();
            assert_eq!(stats.start_nodes, 3);
            assert_eq!(stats.stopped_paths, 3);
            assert_eq!(stats.evaluated_edges, 3 * (FANOUT + 1));
            assert_eq!(stats.parallel_edges, 2);
            assert_eq!(stats.max_depth, 1);
            Ok(())
        })
    }
}
