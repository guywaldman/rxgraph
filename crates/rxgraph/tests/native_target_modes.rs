use std::result::Result;
use std::{
    borrow::Cow,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use anyhow::Result as AnyResult;
use rxgraph::{
    EdgeIndex, Evaluation, GraphId, NodeIndex, SearchOptions, TargetOptions, Transition,
    TraversalStrategy,
    native::{self, GraphStore, OutgoingEdge},
};

struct Store {
    edges: Vec<Vec<OutgoingEdge>>,
    dense: bool,
}
impl Store {
    fn new(dense: bool) -> Self {
        Self {
            dense,
            edges: vec![
                vec![
                    OutgoingEdge {
                        edge: rxgraph::EdgeIndex(0),
                        dest: rxgraph::NodeIndex(1),
                    },
                    OutgoingEdge {
                        edge: rxgraph::EdgeIndex(1),
                        dest: rxgraph::NodeIndex(2),
                    },
                ],
                vec![OutgoingEdge {
                    edge: rxgraph::EdgeIndex(2),
                    dest: rxgraph::NodeIndex(3),
                }],
                vec![OutgoingEdge {
                    edge: rxgraph::EdgeIndex(3),
                    dest: rxgraph::NodeIndex(4),
                }],
                vec![],
                vec![],
            ],
        }
    }
}
impl GraphStore for Store {
    type Node = ();
    type Edge = ();
    fn node_index(&self, id: GraphId<'_>) -> Result<Option<NodeIndex>, rxgraph::GraphError> {
        Ok(match id {
            GraphId::U64(id) if id < self.edges.len() as u64 => Some(rxgraph::NodeIndex(id as u32)),
            _ => None,
        })
    }
    fn external_node(&self, id: NodeIndex) -> Result<Option<GraphId<'_>>, rxgraph::GraphError> {
        Ok(Some(GraphId::U64(u64::from(id))))
    }
    fn external_edge(&self, id: EdgeIndex) -> Result<Option<GraphId<'_>>, rxgraph::GraphError> {
        Ok(Some(GraphId::U64(u64::from(id))))
    }
    fn dense_node_count(&self) -> Option<usize> {
        self.dense.then_some(self.edges.len())
    }
    fn outgoing(&self, id: NodeIndex) -> Result<&[OutgoingEdge], rxgraph::GraphError> {
        Ok(&self.edges[usize::from(id)])
    }
    fn node(&self, _: NodeIndex) -> Result<&(), rxgraph::GraphError> {
        Ok(&())
    }
    fn edge(&self, _: EdgeIndex) -> Result<&(), rxgraph::GraphError> {
        Ok(&())
    }
}

#[derive(Clone)]
struct Machine {
    targets: Vec<NodeIndex>,
    stateful: bool,
    post: Arc<AtomicUsize>,
}
impl native::Kernel for Machine {
    type Node = ();
    type Edge = ();
    type State = u32;
    type Error = rxgraph::GraphError;
    fn initial_state(&self, _: &native::StartCtx<'_, (), ()>) -> Result<u32, Self::Error> {
        Ok(0)
    }
    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, (), (), u32>,
    ) -> Result<Transition<u32>, Self::Error> {
        Ok(if cx.dest_index() == rxgraph::NodeIndex(3) {
            Transition::Complete(cx.state() + 1)
        } else {
            Transition::Continue(cx.state() + 1)
        })
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &native::TargetCtx<'a, (), (), u32>,
    ) -> Result<Option<Cow<'a, [NodeIndex]>>, Self::Error> {
        if let native::TargetCtx::Edge { child: Some(_), .. } = cx {
            self.post.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some(Cow::Borrowed(&self.targets)))
    }
    fn targets_depend_on_child_state(&self) -> bool {
        self.stateful
    }
}

struct Unbounded(Machine);
impl native::Kernel for Unbounded {
    type Node = ();
    type Edge = ();
    type State = u32;
    type Error = rxgraph::GraphError;
    fn initial_state(&self, cx: &native::StartCtx<'_, (), ()>) -> Result<u32, Self::Error> {
        self.0.initial_state(cx)
    }
    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, (), (), u32>,
    ) -> Result<Transition<u32>, Self::Error> {
        self.0.transition(cx)
    }
}

struct StateRefines;
impl native::Kernel for StateRefines {
    type Node = ();
    type Edge = ();
    type State = u32;
    type Error = rxgraph::GraphError;
    fn initial_state(&self, _: &native::StartCtx<'_, (), ()>) -> Result<u32, Self::Error> {
        Ok(0)
    }
    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, (), (), u32>,
    ) -> Result<Transition<u32>, Self::Error> {
        Ok(if cx.dest_index() == rxgraph::NodeIndex(3) {
            Transition::Complete(cx.state() + 1)
        } else {
            Transition::Continue(cx.state() + 1)
        })
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &native::TargetCtx<'a, (), (), u32>,
    ) -> Result<Option<Cow<'a, [NodeIndex]>>, Self::Error> {
        match cx {
            native::TargetCtx::Edge {
                edge,
                child: Some(1),
                ..
            } if edge.dest_index() == rxgraph::NodeIndex(2) => Ok(Some(Cow::Borrowed(&[]))),
            _ => Ok(Some(Cow::Borrowed(&[rxgraph::NodeIndex(3)]))),
        }
    }
}

fn run() -> SearchOptions {
    SearchOptions {
        start_nodes: vec![0u64.into()],
        strategy: TraversalStrategy::BreadthFirst,
        parallel: false,
        intermediate_states: true,
        ..Default::default()
    }
}
fn opts(evaluation: Evaluation, reverse: bool) -> TargetOptions {
    TargetOptions {
        evaluation,
        reverse,
        release_expanded: true,
    }
}

#[test]
fn native_target_modes_match_search_and_stream() -> AnyResult<()> {
    let store = Store::new(true);
    let post = Arc::new(AtomicUsize::new(0));
    for evaluation in [Evaluation::Incremental, Evaluation::Lazy] {
        for reverse in [false, true] {
            let kernel = Machine {
                targets: vec![rxgraph::NodeIndex(3)],
                stateful: true,
                post: post.clone(),
            };
            let baseline = native::search(&store, kernel.clone(), run())?;
            let optimized = native::search(
                &store,
                kernel.clone(),
                run().with_optimizations(opts(evaluation, reverse)),
            )?;
            assert_eq!(baseline.paths, optimized.paths);
            let stream = native::search_batches(
                &store,
                kernel,
                run().with_optimizations(opts(evaluation, reverse)),
                1,
            )?;
            let paths = stream
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            assert_eq!(baseline.paths, paths);
        }
    }
    assert!(post.load(Ordering::Relaxed) > 0);
    Ok(())
}

#[test]
fn native_timeout_covers_reverse_preparation_and_fuses_the_stream() -> AnyResult<()> {
    // Reverse preparation would reject this non-enumerable store if it ran.
    let store = Store::new(false);
    let kernel = StateRefines;
    let run = SearchOptions {
        timeout: Some(std::time::Duration::ZERO),
        ..run()
    }
    .with_optimizations(opts(Evaluation::Lazy, true));
    let err = native::search(&store, kernel, run.clone()).unwrap_err();
    assert!(
        matches!(err, rxgraph::SearchError::Graph(ref e) if e.is_timeout() && e.kind() == rxgraph::GraphErrorKind::Timeout)
    );
    let mut stream = native::search_batches(&store, StateRefines, run, 1)?;
    assert!(
        matches!(stream.next().unwrap().unwrap_err(), rxgraph::SearchError::Graph(e) if e.is_timeout())
    );
    assert!(stream.next().is_none());
    Ok(())
}

#[test]
fn native_post_transition_hook_is_optional() -> AnyResult<()> {
    let store = Store::new(true);
    for stateful in [false, true] {
        let post = Arc::new(AtomicUsize::new(0));
        let kernel = Machine {
            targets: vec![rxgraph::NodeIndex(3)],
            stateful,
            post: post.clone(),
        };
        let result = native::search(
            &store,
            kernel,
            run().with_optimizations(opts(Evaluation::Incremental, false)),
        )?;
        assert_eq!(result.paths.len(), 1);
        assert_eq!(post.load(Ordering::Relaxed) > 0, stateful);
    }
    Ok(())
}

#[test]
fn native_validates_target_ids_and_dense_reverse_requirements() -> AnyResult<()> {
    let post = Arc::new(AtomicUsize::new(0));
    let unknown = Machine {
        targets: vec![rxgraph::NodeIndex(99)],
        stateful: false,
        post: post.clone(),
    };
    let err = native::search(
        &Store::new(true),
        unknown,
        run().with_optimizations(opts(Evaluation::Incremental, false)),
    )
    .unwrap_err();
    assert!(err.to_string().contains("unknown target node"));
    let kernel = Machine {
        targets: vec![rxgraph::NodeIndex(3)],
        stateful: false,
        post,
    };
    assert!(
        native::search(
            &Store::new(false),
            kernel.clone(),
            run().with_optimizations(opts(Evaluation::Incremental, false))
        )
        .is_ok()
    );
    let err = native::search(
        &Store::new(false),
        kernel,
        run().with_optimizations(opts(Evaluation::Incremental, true)),
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("dense, enumerable topology"));
    Ok(())
}

#[test]
fn native_unknown_bounds_preserve_paths() -> AnyResult<()> {
    let store = Store::new(true);
    let kernel = Machine {
        targets: vec![rxgraph::NodeIndex(3)],
        stateful: false,
        post: Arc::new(AtomicUsize::new(0)),
    };
    let expected = native::search(&store, Unbounded(kernel.clone()), run())?;
    for evaluation in [Evaluation::Incremental, Evaluation::Lazy] {
        let actual = native::search(
            &store,
            Unbounded(kernel.clone()),
            run().with_optimizations(opts(evaluation, true)),
        )?;
        assert_eq!(expected.paths, actual.paths);
    }
    Ok(())
}

#[test]
fn child_state_refinement_preserves_native_results() -> AnyResult<()> {
    let store = Store::new(true);
    let expected = native::search(&store, StateRefines, run())?;
    for evaluation in [Evaluation::Incremental, Evaluation::Lazy] {
        let actual = native::search(
            &store,
            StateRefines,
            run().with_optimizations(opts(evaluation, false)),
        )?;
        assert_eq!(expected.paths, actual.paths);
    }
    Ok(())
}
