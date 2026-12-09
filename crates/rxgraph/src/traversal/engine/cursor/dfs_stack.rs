use super::*;

#[derive(Clone, Copy)]
struct VisitSummary {
    order: PathOrder,
    visits: VisitFingerprint,
}

/// Search states remain live while their frames can still expand siblings.
/// Only the shallow prefixes need fingerprints; deeper searches use counts.
pub(super) struct DfsStack<S> {
    pub(super) steps: Vec<DfsStep>,
    pub(super) states: Vec<S>,
    summaries: Vec<VisitSummary>,
    visits: Option<SparseVisits>,
}

impl<S> Default for DfsStack<S> {
    fn default() -> Self {
        Self {
            steps: Vec::new(),
            states: Vec::new(),
            summaries: Vec::new(),
            visits: None,
        }
    }
}

impl<S> DfsStack<S> {
    pub(super) fn push(&mut self, step: DfsStep, state: S) {
        if self.steps.len() < DFS_SCAN_DEPTH {
            let summary = match self.summaries.last() {
                Some(parent) => {
                    let mut visits = parent.visits;
                    visits.insert(step.node);
                    VisitSummary {
                        order: parent
                            .order
                            .extend(self.steps.last().unwrap().node, step.node),
                        visits,
                    }
                }
                None => VisitSummary {
                    order: PathOrder::INITIAL,
                    visits: VisitFingerprint::for_node(step.node),
                },
            };
            self.summaries.push(summary);
        }
        self.steps.push(step);
        self.states.push(state);
        if let Some(visits) = &mut self.visits {
            visits.increment(step.node);
        } else if self.steps.len() > DFS_SCAN_DEPTH {
            let mut visits = SparseVisits::default();
            for step in &self.steps {
                visits.increment(step.node);
            }
            self.visits = Some(visits);
        }
    }

    pub(super) fn pop(&mut self) {
        let step = self.steps.pop().expect("active path");
        self.states.pop().expect("active state");
        self.summaries.truncate(self.steps.len());
        if let Some(visits) = &mut self.visits {
            visits.decrement(step.node);
            if self.steps.len() <= DFS_SCAN_DEPTH / 2 {
                self.visits = None;
            }
        }
    }

    pub(super) fn might_have_visited(&self, node: NodeIndex) -> bool {
        if let Some(visits) = &self.visits {
            return visits.count(node) != 0;
        }
        let summary = self.summaries.last().expect("active path");
        let last = self.steps.last().expect("active path").node;
        summary.visits.might_contain(node) && !summary.order.proves_absent(last, node)
    }

    pub(super) fn can_visit(&self, node: NodeIndex, max_visits: usize) -> bool {
        match &self.visits {
            Some(visits) => visits.count(node) < max_visits,
            None => {
                !self.might_have_visited(node)
                    || self
                        .steps
                        .iter()
                        .rev()
                        .filter(|step| step.node == node)
                        .take(max_visits)
                        .count()
                        < max_visits
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_is_compact_and_revisits_survive_depth_transitions() {
        assert_eq!(std::mem::size_of::<DfsStep>(), 12);
        let mut stack = DfsStack::default();
        for i in 0..40 {
            stack.push(
                DfsStep {
                    node: NodeIndex(i % 7),
                    incoming_edge: Some(EdgeIndex(i)),
                },
                i,
            );
            assert_eq!(
                stack.can_visit(NodeIndex(2), 4),
                stack
                    .steps
                    .iter()
                    .filter(|s| s.node == NodeIndex(2))
                    .count()
                    < 4
            );
        }
        for _ in 0..39 {
            stack.pop();
            for node in 0..9 {
                let expected = stack
                    .steps
                    .iter()
                    .filter(|s| s.node == NodeIndex(node))
                    .count();
                assert_eq!(stack.can_visit(NodeIndex(node), 4), expected < 4);
                assert!(
                    !stack.might_have_visited(NodeIndex(node))
                        || expected > 0
                        || stack.visits.is_none()
                );
            }
        }
    }
    #[test]
    fn visit_counts_match_stack_through_branching() {
        let mut stack = DfsStack::default();
        let mut random = 7_u32;
        for _ in 0..10_000 {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            if stack.steps.len() > 1 && random & 3 == 0 {
                stack.pop();
            } else if stack.steps.len() < 64 {
                stack.push(
                    DfsStep {
                        node: NodeIndex((random >> 8) % 19),
                        incoming_edge: None,
                    },
                    (),
                );
            }
            for node in 0..20 {
                let count = stack
                    .steps
                    .iter()
                    .filter(|step| step.node == NodeIndex(node))
                    .count();
                assert!(count == 0 || stack.might_have_visited(NodeIndex(node)));
                for max in 1..4 {
                    assert_eq!(stack.can_visit(NodeIndex(node), max), count < max);
                }
            }
        }
    }
}
