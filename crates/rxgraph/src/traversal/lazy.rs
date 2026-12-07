//! Opt-in search that evaluates the exact kernel when a possible ending is reached.
use std::sync::Arc;

use crate::{EdgeIndex, Graph, GraphId, GraphPath, NodeIndex};
use anyhow::{Result, bail};

use super::{
    engine::{Action, Candidate, PathEntry, SearchAdapter},
    targets::{Reverse, TargetBackend, TargetBound, intersect},
};

#[derive(Clone)]
struct Frame {
    parent: Option<Arc<Frame>>,
    src: NodeIndex,
    edge: EdgeIndex,
    dest: NodeIndex,
}

impl Drop for Frame {
    fn drop(&mut self) {
        let mut parent = self.parent.take();
        while let Some(frame) = parent {
            match Arc::try_unwrap(frame) {
                Ok(mut frame) => parent = frame.parent.take(),
                Err(shared) => {
                    drop(shared);
                    break;
                }
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct LazyState<S> {
    start: NodeIndex,
    path: Option<Arc<Frame>>,
    targets: TargetBound,
    pub(crate) final_state: Option<S>,
    pub(crate) history: Option<Vec<S>>,
}

pub(crate) struct LazyAdapter<'k, A> {
    pub(crate) inner: A,
    pub(crate) reverse: Option<&'k Reverse>,
    pub(crate) retain_history: bool,
    pub(crate) release_expanded: bool,
}

impl<A: TargetBackend> SearchAdapter for LazyAdapter<'_, A> {
    type State = LazyState<A::State>;
    type Path = A::Path;
    type Cache = A::Cache;

    fn node_index(&self, external: GraphId<'_>) -> Result<Option<NodeIndex>> {
        self.inner.node_index(external)
    }
    fn initial_state(&self, start: NodeIndex) -> Result<Self::State> {
        let targets = self.inner.possible_start(start, None)?;
        Ok(LazyState {
            start,
            path: None,
            targets,
            final_state: None,
            history: None,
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
        self.release_expanded
    }
    fn eval_edge(
        &self,
        candidate: Candidate,
        parent: &Self::State,
        cache: &Self::Cache,
    ) -> Result<Option<(Self::State, Action)>> {
        let Candidate {
            src, edge, dest, ..
        } = candidate;
        let targets = parent.targets.clone();
        if targets.as_ref().is_some_and(|t| t.is_empty()) {
            return Ok(None);
        }
        let update = self
            .inner
            .possible_edge(candidate, (None, None), cache, &targets)?;
        let targets = intersect(&targets, update);
        if targets.as_ref().is_some_and(|t| t.is_empty()) {
            return Ok(None);
        }
        if self
            .reverse
            .is_some_and(|reverse| !reverse.reachable(dest, &targets))
        {
            return Ok(None);
        }
        let frame = Arc::new(Frame {
            parent: parent.path.clone(),
            src,
            edge,
            dest,
        });
        let mut state = LazyState {
            start: parent.start,
            path: Some(frame),
            targets,
            final_state: None,
            history: None,
        };
        if state.targets.as_ref().is_some_and(|t| !t.contains(&dest)) {
            return Ok(Some((state, Action::Continue)));
        }
        let mut edges = Vec::new();
        let mut cursor = state.path.as_deref();
        while let Some(frame) = cursor {
            edges.push(frame);
            cursor = frame.parent.as_deref();
        }
        edges.reverse();
        let mut exact = self.inner.initial_state(state.start)?;
        let initial = self.inner.possible_start(state.start, None)?;
        let mut replay_targets = intersect(
            &initial,
            self.inner.possible_start(state.start, Some(&exact))?,
        );
        let mut history = self.retain_history.then(|| vec![exact.clone()]);
        for (index, frame) in edges.iter().enumerate() {
            let replay = Candidate {
                src: frame.src,
                edge: frame.edge,
                dest: frame.dest,
                depth: index + 1,
            };
            let update =
                self.inner
                    .possible_edge(replay, (Some(&exact), None), cache, &replay_targets)?;
            replay_targets = intersect(&replay_targets, update);
            if replay_targets.as_ref().is_some_and(|t| t.is_empty()) {
                return Ok(None);
            }
            let Some((child, complete)) = self.inner.eval_edge(replay, &exact, cache)? else {
                return Ok(None);
            };
            if self.inner.target_needs_post() {
                let update = self.inner.possible_edge(
                    replay,
                    (Some(&exact), Some(&child)),
                    cache,
                    &replay_targets,
                )?;
                replay_targets = intersect(&replay_targets, update);
            }
            if complete.emits()
                && replay_targets
                    .as_ref()
                    .is_some_and(|targets| !targets.contains(&frame.dest))
            {
                bail!("possible_targets excluded a completed path ending");
            }
            if replay_targets.as_ref().is_some_and(|t| t.is_empty()) {
                return Ok(None);
            }
            if let Some(history) = &mut history {
                history.push(child.clone());
            }
            exact = child;
            if complete == Action::Yield && index + 1 == edges.len() {
                state.final_state = Some(exact);
                state.history = history;
                return Ok(Some((state, Action::Yield)));
            }
            if complete == Action::Complete {
                if index + 1 != edges.len() {
                    bail!("possible_targets omitted an earlier completed path");
                }
                state.final_state = Some(exact);
                state.history = history;
                return Ok(Some((state, Action::Complete)));
            }
        }
        // The candidate may itself be an intermediate node. Preserve the exact
        // refinement while leaving its descendants eligible for traversal.
        if let Some(replay) = replay_targets {
            state.targets = intersect(&state.targets, Some(replay));
        }
        if state.targets.as_ref().is_some_and(|t| t.is_empty()) {
            return Ok(None);
        }
        Ok(Some((state, Action::Continue)))
    }
    fn materialize(
        &self,
        arena: &[PathEntry<Self::State>],
        path: usize,
        history: bool,
    ) -> Result<Self::Path> {
        self.inner.materialize_lazy(arena, path, history)
    }
}

pub(crate) fn materialize_graph_lazy<'g, S, O>(
    graph: &'g Graph,
    arena: &[PathEntry<LazyState<S>>],
    path: usize,
    history: bool,
    project: impl Fn(&S) -> Result<O>,
) -> Result<GraphPath<'g, O>> {
    let completed = arena[path].state();
    let state = project(
        completed
            .final_state
            .as_ref()
            .expect("completed path has exact state"),
    )?;
    let intermediate_states = history
        .then(|| {
            completed
                .history
                .as_ref()
                .expect("history was retained")
                .iter()
                .map(project)
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let (nodes, edges) = super::algo::graph_path_ids(graph, arena, path, |_| Ok(()))?;
    Ok(GraphPath {
        nodes,
        edges,
        state,
        intermediate_states,
    })
}

#[cfg(test)]
mod tests {
    use super::{Arc, Frame};

    #[test]
    fn drops_deep_prefix_without_recursive_stack_growth() {
        let mut path = None;
        for i in 0..100_000 {
            path = Some(Arc::new(Frame {
                parent: path,
                src: crate::NodeIndex(i),
                edge: crate::EdgeIndex(i),
                dest: crate::NodeIndex(i + 1),
            }));
        }
        drop(path);
    }
}
