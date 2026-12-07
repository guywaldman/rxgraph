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
                let result = worker.advance(adapter, remaining);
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
                        let result = worker.advance(adapter, quota);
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
    Serial(Cursor<S, C>),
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
                cursor: Cursor::new(run)?,
                pending: VecDeque::new(),
                expanded: Vec::new(),
                jobs: Vec::new(),
                caches: Vec::new(),
                probed_depth: None,
            }))
        } else {
            Ok(Self::Serial(Cursor::new(run)?))
        }
    }
    pub(crate) fn stats(&self) -> SearchStats {
        match self {
            Self::Serial(c) => c.stats,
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
    cursor: Cursor<S, C>,
    // Drain worker-owned buffers in frontier order across pulls.
    pending: VecDeque<std::vec::IntoIter<EvaluatedEdge<S>>>,
    /// Evaluated parents retain their frontier references until the pending
    /// transitions are materialized or linked into the next frontier.
    expanded: Vec<usize>,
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
        // The untimed instantiation removes all polling from the Rayon jobs.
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
                    if let Some(child) = c.accept::<_, true>(adapter, parent, edge, &mut paths)? {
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
                for parent in self.expanded.drain(..) {
                    c.bfs_slots.release(&mut c.arena, parent);
                }
            }
            if !paths.is_empty() {
                break;
            }
            let Some(&first) = c.frontier.front() else {
                c.done = true;
                break;
            };
            // Small frontiers use the same direct cursor as serial search. Recheck
            // after each bounded chunk so growing frontiers can still use workers.
            let depth = c.arena[first].depth;
            if depth >= c.cfg.max_depth {
                c.done = true;
                break;
            }
            let mut frontier_edges = 0;
            if c.frontier.len() < MIN_PAR_FRONTIER {
                for &parent in &c.frontier {
                    if c.arena[parent].depth != depth || frontier_edges >= MIN_PAR_EDGES {
                        break;
                    }
                    frontier_edges += adapter.out_degree(c.arena[parent].node)?;
                }
            }
            let small_frontier =
                c.frontier.len() < MIN_PAR_FRONTIER && frontier_edges < MIN_PAR_EDGES;
            let probe =
                !small_frontier && size <= SMALL_PATH_REQUEST && self.probed_depth != Some(depth);
            if small_frontier || probe {
                // A short serial pass can satisfy a small pull without a full
                // speculative parallel batch. Keep parallelism for the rest of the layer.
                let work_limit = if probe {
                    self.probed_depth = Some(depth);
                    EARLY_PATH_PROBE
                } else {
                    WORK_QUANTUM
                };
                paths = c.advance_bfs::<_, TIMED>(adapter, size, work_limit)?;
                if let Some(progress) = &mut c.progress {
                    progress.tick(&c.stats);
                }
                if !paths.is_empty() {
                    break;
                }
                continue;
            }
            c.bfs_prefetched = 0;
            let jobs = &mut self.jobs;
            jobs.clear();
            let frontier_count = c.frontier.len();
            if adapter.prefetches_outgoing() {
                let nodes = c
                    .frontier
                    .iter()
                    .take(WORK_QUANTUM)
                    .take_while(|&&p| c.arena[p].depth == depth)
                    .map(|&p| c.arena[p].node)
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
                let Some(&parent) = c.frontier.front() else {
                    break;
                };
                if c.arena[parent].depth != depth {
                    break;
                }
                let count = match c.bfs_count {
                    Some(count) => count,
                    None => {
                        let count = adapter.out_degree(c.arena[parent].node)?;
                        c.bfs_count = Some(count);
                        count
                    }
                };
                if c.bfs_edge == count {
                    deadline.check_every(self.expanded.len())?;
                    c.frontier.pop_front();
                    self.expanded.push(parent);
                    c.bfs_edge = 0;
                    c.bfs_count = None;
                    continue;
                }
                let end = count.min(c.bfs_edge + (WORK_QUANTUM - edge_total).min(job_size));
                jobs.push((parent, c.bfs_edge, end));
                edge_total += end - c.bfs_edge;
                c.bfs_edge = end;
            }
            let parallel = edge_total >= MIN_PAR_EDGES || frontier_count >= MIN_PAR_FRONTIER;
            let evaluate = |jobs: &[(usize, usize, usize)],
                            cache: &C|
             -> Result<EvaluatedChunk<S>> {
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
                    adapter.for_each_range(c.arena[parent].node, start, end, |edge, dest| {
                        if let Some(edge) = eval_arena_edge(
                            adapter,
                            &c.arena,
                            parent,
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
                // Split on cumulative edge counts to balance uneven node degrees.
                let mut chunks = Vec::with_capacity(threads);
                let per_worker = edge_total.div_ceil(threads);
                let mut chunk_start = 0;
                let mut assigned = 0;
                for (i, &(_, start, end)) in jobs.iter().enumerate() {
                    assigned += end - start;
                    if assigned >= (chunks.len() + 1) * per_worker {
                        chunks.push(&jobs[chunk_start..=i]);
                        chunk_start = i + 1;
                    }
                }
                if chunk_start < jobs.len() {
                    chunks.push(&jobs[chunk_start..]);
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
                    jobs,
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
                for &parent in &self.expanded {
                    c.arena[parent].state = None;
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

        fn node_index(&self, _: GraphId) -> Result<Option<NodeIndex>> {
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
        fn materialize(
            &self,
            arena: &[PathEntry<usize>],
            mut path: usize,
            history: bool,
        ) -> Result<Self::Path> {
            assert!(history);
            let mut result = Vec::new();
            loop {
                let entry = &arena[path];
                result.push((entry.node, *entry.state()));
                let Some(parent) = entry.parent else { break };
                path = parent;
            }
            result.reverse();
            Ok(result)
        }
    }

    #[test]
    fn bfs_reuses_slots_for_finished_branches() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        pool.install(|| {
            for parallel in [false, true] {
                let run = SearchOptions {
                    start_nodes: vec![GraphId(0)],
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
                let cursor = match &cursor {
                    GraphCursor::Serial(cursor) => cursor,
                    GraphCursor::ParallelBfs(bfs) => &bfs.cursor,
                    GraphCursor::ParallelDfs(_) => unreachable!(),
                };
                if parallel {
                    assert!(cursor.stats.parallel_edges > 0);
                }
                assert!(cursor.stats.path_entries > FANOUT * (usize::from(DEPTH) - 1));
                assert!(cursor.arena.len() <= 2 * FANOUT + usize::from(DEPTH) + 1);
            }
            Ok(())
        })
    }

    #[test]
    fn dfs_tracks_repeated_nodes_across_the_scan_threshold() -> Result<()> {
        let run = SearchOptions {
            start_nodes: vec![GraphId(0)],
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
            start_nodes: vec![GraphId(0); MIN_PAR_FRONTIER],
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
                start_nodes: vec![GraphId(0); 3],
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
