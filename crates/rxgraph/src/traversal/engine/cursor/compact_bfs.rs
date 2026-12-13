use super::*;

/// A frontier entry owns its current state and visit summary; ancestors retain
/// only their compact path step unless state history was requested.
pub(super) struct Active<S> {
    pub(super) slot: u32,
    pub(super) state: Option<S>,
    pub(super) depth: usize,
    pub(super) order: PathOrder,
    pub(super) visits: VisitFingerprint,
}

pub(super) struct Arena<S> {
    pub(super) steps: Vec<BfsStep>,
    pub(super) owners: Vec<usize>,
    pub(super) states: Vec<Option<S>>,
    pub(super) free: u32,
    pub(super) retain_states: bool,
}
impl<S> Arena<S> {
    fn new(retain_states: bool) -> Self {
        Self {
            steps: Vec::new(),
            owners: Vec::new(),
            states: Vec::new(),
            free: u32::MAX,
            retain_states,
        }
    }
    #[inline(always)]
    fn insert(
        &mut self,
        step: BfsStep,
        state: S,
        depth: usize,
        order: PathOrder,
        visits: VisitFingerprint,
    ) -> Result<Active<S>> {
        let index = if self.free != u32::MAX {
            let slot = self.free;
            self.free = self.steps[slot as usize].parent;
            self.steps[slot as usize] = step;
            self.owners[slot as usize] = 1;
            slot
        } else {
            let slot = u32::try_from(self.steps.len()).context("too many BFS path slots")?;
            anyhow::ensure!(slot != u32::MAX, "too many BFS path slots");
            self.steps.push(step);
            self.owners.push(1);
            if self.retain_states {
                self.states.push(None);
            }
            slot
        };
        if step.parent != u32::MAX {
            self.owners[step.parent as usize] += 1;
        }
        let state = if self.retain_states {
            self.states[index as usize] = Some(state);
            None
        } else {
            Some(state)
        };
        Ok(Active {
            slot: index,
            state,
            depth,
            order,
            visits,
        })
    }
    pub(super) fn state<'a>(&'a self, active: &'a Active<S>) -> &'a S {
        active
            .state
            .as_ref()
            .or_else(|| self.states[active.slot as usize].as_ref())
            .expect("active state")
    }
    pub(super) fn view<'a>(&'a self, active: &'a Active<S>) -> PathView<'a, S> {
        PathView::Bfs {
            steps: &self.steps,
            states: &self.states,
            leaf: &self.steps[active.slot as usize],
            leaf_state: self.state(active),
            depth: active.depth,
        }
    }
    pub(super) fn release(&mut self, mut slot: u32) {
        loop {
            let index = slot as usize;
            self.owners[index] -= 1;
            if self.owners[index] != 0 {
                break;
            }
            if self.retain_states {
                self.states[index] = None;
            }
            let parent = std::mem::replace(&mut self.steps[index].parent, self.free);
            self.free = slot;
            if parent == u32::MAX {
                break;
            }
            slot = parent;
        }
    }
    pub(super) fn can_visit(&self, active: &Active<S>, node: NodeIndex, max: usize) -> bool {
        let leaf = self.steps[active.slot as usize];
        if !active.visits.might_contain(node) || active.order.proves_absent(leaf.node, node) {
            return true;
        }
        let mut index = active.slot;
        let mut count = 0;
        loop {
            let step = self.steps[index as usize];
            if step.node == node {
                count += 1;
                if count >= max {
                    return false;
                }
            }
            if step.parent == u32::MAX {
                return true;
            }
            index = step.parent;
        }
    }
}

#[inline(always)]
pub(super) fn eval_compact_edge<A: SearchAdapter>(
    adapter: &A,
    arena: &Arena<A::State>,
    parent: &Active<A::State>,
    (edge, dest): (EdgeIndex, NodeIndex),
    cfg: &RunConfig,
    stats: &mut SearchStats,
    cache: &A::Cache,
) -> Result<Option<EdgeEval<A::State>>> {
    let node = arena.steps[parent.slot as usize].node;
    if !arena.can_visit(parent, dest, cfg.max_visits_per_node)
        || match cfg.max_visits_per_cycle {
            Some(limit)
                if parent.visits.might_contain(dest) && !parent.order.proves_absent(node, dest) =>
            {
                exceeds_cycle_limit_view(&arena.view(parent), edge, dest, limit, cfg.deadline)?
            }
            _ => false,
        }
    {
        stats.skipped_revisits += 1;
        return Ok(None);
    }
    stats.evaluated_edges += 1;
    let candidate = Candidate {
        src: node,
        edge,
        dest,
        depth: parent.depth + 1,
    };
    let Some((state, action)) = adapter.eval_edge(candidate, arena.state(parent), cache)? else {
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

pub(crate) struct CompactBfs<S, C> {
    pub(super) cfg: RunConfig,
    pub(super) arena: Arena<S>,
    pub(super) frontier: VecDeque<Active<S>>,
    pub(super) current: Option<Active<S>>,
    pub(super) edge: usize,
    pub(super) count: Option<usize>,
    pub(super) prefetched: usize,
    pub(super) progress: Option<Progress>,
    pub(super) cache: Option<C>,
    pub(super) emitted: usize,
    pub(super) initialized: bool,
    pub(super) done: bool,
    pub(super) stats: SearchStats,
}
impl<S: Clone, C> CompactBfs<S, C> {
    pub(super) fn new(cfg: RunConfig) -> Result<Self> {
        if cfg.max_visits_per_node == 0 {
            bail!("max_visits_per_node must be at least 1");
        }
        let progress = Some(Progress::new(cfg.progress));
        Ok(Self {
            cfg,
            arena: Arena::new(false),
            frontier: VecDeque::new(),
            current: None,
            edge: 0,
            count: None,
            prefetched: 0,
            progress,
            cache: None,
            emitted: 0,
            initialized: false,
            done: false,
            stats: SearchStats::default(),
        })
    }
    #[cfg(test)]
    pub(super) fn allocated_slots(&self) -> usize {
        self.arena.steps.len()
    }
    pub(super) fn close(&mut self) {
        if let Some(progress) = self.progress.take() {
            progress.finish(&self.stats);
        }
        self.done = true;
        self.arena = Arena::new(false);
        self.frontier = VecDeque::new();
        self.current = None;
        self.cache = None;
        self.cfg.start_nodes = Vec::new();
    }
    pub(super) fn initialize<A: SearchAdapter<State = S, Cache = C>>(
        &mut self,
        adapter: &A,
    ) -> Result<()> {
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
        self.arena.retain_states =
            self.cfg.intermediate_states || !adapter.can_release_expanded_states();
        for (i, external) in self.cfg.start_nodes.iter().enumerate() {
            self.cfg.deadline.check_every(i)?;
            let node = adapter
                .resolve_node(*external)?
                .with_context(|| format!("unknown start node {external}"))?;
            let state = adapter.initial_state(node)?;
            let step = BfsStep {
                node,
                edge: EdgeIndex(0),
                parent: u32::MAX,
            };
            let active = self.arena.insert(
                step,
                state,
                0,
                PathOrder::INITIAL,
                VisitFingerprint::for_node(node),
            )?;
            self.frontier.push_back(active);
            self.stats.start_nodes += 1;
            self.stats.path_entries += 1;
        }
        Ok(())
    }
    #[inline(always)]
    pub(super) fn accept<A: SearchAdapter<State = S, Cache = C>>(
        &mut self,
        adapter: &A,
        parent: &Active<S>,
        edge: EdgeEval<S>,
        paths: &mut Vec<A::Path>,
    ) -> Result<Option<Active<S>>> {
        let depth = parent.depth + 1;
        self.stats.accepted_edges += 1;
        self.stats.path_entries += 1;
        self.stats.max_depth = self.stats.max_depth.max(depth);
        let action = edge.action;
        let continue_path = action != Action::Complete && depth < self.cfg.max_depth;
        if !continue_path && !action.emits() {
            return Ok(None);
        }
        let step = BfsStep {
            node: edge.dest,
            edge: edge.edge,
            parent: parent.slot,
        };
        if continue_path {
            let previous = self.arena.steps[parent.slot as usize].node;
            let order = parent.order.extend(previous, edge.dest);
            let mut visits = parent.visits;
            visits.insert(edge.dest);
            let child = self.arena.insert(step, edge.state, depth, order, visits)?;
            if action.emits() {
                let path =
                    adapter.materialize(&self.arena.view(&child), self.cfg.intermediate_states)?;
                paths.push(path);
                self.emitted += 1;
            }
            Ok(Some(child))
        } else {
            if action.emits() {
                let view = PathView::Bfs {
                    steps: &self.arena.steps,
                    states: &self.arena.states,
                    leaf: &step,
                    leaf_state: &edge.state,
                    depth,
                };
                paths.push(adapter.materialize(&view, self.cfg.intermediate_states)?);
                self.emitted += 1;
                if action == Action::Complete {
                    self.stats.stopped_paths += 1;
                }
            }
            Ok(None)
        }
    }
    pub(super) fn advance<A: SearchAdapter<State = S, Cache = C>, const TIMED: bool>(
        &mut self,
        adapter: &A,
        limit: usize,
        work_limit: usize,
        paths: &mut Vec<A::Path>,
    ) -> Result<()> {
        let end_count = paths.len().saturating_add(limit);
        let mut work = 0;
        let mut checkpoint = if TIMED { 1 } else { work_limit };
        let prefetches = adapter.prefetches_outgoing();
        while work < work_limit && paths.len() < end_count {
            if TIMED && work == checkpoint {
                self.cfg.deadline.check()?;
                checkpoint = work_limit.min(work + Deadline::POLL_INTERVAL);
            }
            let Some(parent) = self.current.take().or_else(|| self.frontier.pop_front()) else {
                self.done = true;
                break;
            };
            if self.prefetched == 0 {
                if parent.depth >= self.cfg.max_depth {
                    self.done = true;
                    break;
                }
                if prefetches {
                    let mut nodes = vec![self.arena.steps[parent.slot as usize].node];
                    nodes.extend(
                        self.frontier
                            .iter()
                            .take(WORK_QUANTUM - 1)
                            .take_while(|p| p.depth == parent.depth)
                            .map(|p| self.arena.steps[p.slot as usize].node),
                    );
                    self.prefetched = nodes.len();
                    adapter.prefetch_outgoing(&nodes)?;
                }
            }
            let node = self.arena.steps[parent.slot as usize].node;
            let count = match self.count {
                Some(count) => count,
                None => {
                    let count = adapter.out_degree(node)?;
                    self.count = Some(count);
                    count
                }
            };
            if self.edge == count {
                let slot = parent.slot;
                drop(parent);
                self.arena.release(slot);
                self.edge = 0;
                self.count = None;
                self.prefetched -= usize::from(prefetches);
                work += 1;
                continue;
            }
            let end = count.min(self.edge + (checkpoint - work));
            let mut consumed = 0;
            adapter.for_each_range(node, self.edge, end, |edge, dest| {
                consumed += 1;
                let Some(evaluated) = eval_compact_edge(
                    adapter,
                    &self.arena,
                    &parent,
                    (edge, dest),
                    &self.cfg,
                    &mut self.stats,
                    self.cache.as_ref().expect("initialized cache"),
                )?
                else {
                    return Ok(true);
                };
                if let Some(child) = self.accept(adapter, &parent, evaluated, paths)? {
                    self.frontier.push_back(child);
                }
                Ok(paths.len() < end_count)
            })?;
            work += consumed;
            self.edge += consumed;
            self.current = Some(parent);
        }
        Ok(())
    }
    pub(super) fn at_limit(&self) -> bool {
        self.cfg.max_paths.is_some_and(|max| self.emitted >= max)
    }
    pub(super) fn batch_limit(&self, size: usize) -> usize {
        self.cfg
            .max_paths
            .map_or(size, |max| size.min(max.saturating_sub(self.emitted)))
    }
    pub(super) fn advance_chunk<A: SearchAdapter<State = S, Cache = C>>(
        &mut self,
        adapter: &A,
        size: usize,
        paths: &mut Vec<A::Path>,
    ) -> Result<()> {
        self.cfg.deadline.check()?;
        self.initialize(adapter)?;
        let limit = self
            .cfg
            .max_paths
            .map_or(size, |max| size.min(max.saturating_sub(self.emitted)));
        if !self.done {
            if self.cfg.deadline.enabled() {
                self.advance::<_, true>(adapter, limit, WORK_QUANTUM, paths)?;
            } else {
                self.advance::<_, false>(adapter, limit, WORK_QUANTUM, paths)?;
            }
        }
        self.cfg.deadline.check()?;
        if self.cfg.max_paths.is_some_and(|max| self.emitted >= max) {
            self.done = true;
        }
        if let Some(progress) = &mut self.progress {
            progress.tick(&self.stats);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_and_history_follow_reused_slots() -> Result<()> {
        assert_eq!(std::mem::size_of::<BfsStep>(), 12);
        let mut arena = Arena::new(true);
        let root = arena.insert(
            BfsStep {
                node: NodeIndex(0),
                edge: EdgeIndex(0),
                parent: u32::MAX,
            },
            10,
            0,
            PathOrder::INITIAL,
            VisitFingerprint::for_node(NodeIndex(0)),
        )?;
        let leaf = arena.insert(
            BfsStep {
                node: NodeIndex(1),
                edge: EdgeIndex(u32::MAX),
                parent: root.slot,
            },
            20,
            1,
            PathOrder::INITIAL,
            VisitFingerprint::for_node(NodeIndex(1)),
        )?;
        let values: Vec<_> = arena
            .view(&leaf)
            .entries()
            .map(|e| (e.node.0, e.incoming_edge.map(|id| id.0), *e.state()))
            .collect();
        assert_eq!(values, [(1, Some(u32::MAX), 20), (0, None, 10)]);
        arena.release(root.slot);
        arena.release(leaf.slot);
        let reused = arena.insert(
            BfsStep {
                node: NodeIndex(2),
                edge: EdgeIndex(0),
                parent: u32::MAX,
            },
            30,
            0,
            PathOrder::INITIAL,
            VisitFingerprint::for_node(NodeIndex(2)),
        )?;
        assert_eq!(*arena.view(&reused).state(), 30);
        assert_eq!(arena.view(&reused).entries().count(), 1);
        Ok(())
    }
}
