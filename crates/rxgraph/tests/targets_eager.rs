use anyhow::Result as AnyResult;
use arrow::array::record_batch;
use rxgraph::ColumnarGraph;
use rxgraph::{
    Graph, NodeId, SearchOptions, TargetOptions, Transition, TraversalStrategy,
    plugin::ColumnarEdgeCtx as EdgeCtx, plugin::ColumnarKernel as Kernel,
    plugin::ColumnarTargetCtx as TargetCtx, plugin::MemoizableKernel,
};
use std::borrow::Cow;
use std::result::Result;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn optimized(run: SearchOptions, options: TargetOptions) -> SearchOptions {
    run.with_optimizations(options)
}

struct DepthTarget(Arc<AtomicUsize>);
impl Kernel for DepthTarget {
    type State = ();
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<(), rxgraph::GraphError> {
        Ok(())
    }
    fn transition(&self, cx: &EdgeCtx<'_, ()>) -> Result<Transition<()>, rxgraph::GraphError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(if cx.dest_id() == NodeId(5) {
            Transition::Complete(())
        } else {
            Transition::Continue(())
        })
    }
    fn possible_targets<'a>(
        &'a self,
        _: &TargetCtx<'_, ()>,
    ) -> Result<Option<Cow<'a, [NodeId]>>, rxgraph::GraphError> {
        Ok(Some(Cow::Owned(vec![NodeId(5)])))
    }
}

#[test]
fn reverse_distance_prunes_paths_that_cannot_finish_within_depth() -> AnyResult<()> {
    let graph = Graph::from_arrow(
        record_batch!(("id", UInt64, [0, 1, 2, 3, 4, 5]))?,
        record_batch!(
            ("id", UInt64, [0, 1, 2, 3, 4, 5]),
            ("src", UInt64, [0, 0, 1, 2, 3, 4]),
            ("dest", UInt64, [1, 2, 5, 3, 4, 5])
        )?,
    )?;
    for strategy in [
        TraversalStrategy::BreadthFirst,
        TraversalStrategy::DepthFirst,
    ] {
        let run = SearchOptions {
            start_nodes: vec![NodeId(0)],
            max_depth: Some(3),
            strategy,
            ..Default::default()
        };
        let baseline_calls = Arc::new(AtomicUsize::new(0));
        let optimized_calls = Arc::new(AtomicUsize::new(0));
        let baseline = graph.search(DepthTarget(baseline_calls.clone()), run.clone())?;
        let optimized = graph.search(
            DepthTarget(optimized_calls.clone()),
            run.with_optimizations(TargetOptions {
                reverse: true,
                release_expanded: false,
            }),
        )?;
        assert_eq!(baseline.paths, optimized.paths);
        assert_eq!(baseline.paths.len(), 1);
        assert!(optimized_calls.load(Ordering::Relaxed) < baseline_calls.load(Ordering::Relaxed));
    }
    Ok(())
}

struct HookSpy(Arc<AtomicUsize>);
impl Kernel for HookSpy {
    type State = ();
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<(), rxgraph::GraphError> {
        Ok(())
    }
    fn transition(&self, _: &EdgeCtx<'_, ()>) -> Result<Transition<()>, rxgraph::GraphError> {
        Ok(Transition::Complete(()))
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &TargetCtx<'_, ()>,
    ) -> Result<Option<Cow<'a, [NodeId]>>, rxgraph::GraphError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok((match cx {
            TargetCtx::Start { .. } => Some(vec![
                rxgraph::NodeId(1),
                rxgraph::NodeId(2),
                rxgraph::NodeId(4),
            ]),
            TargetCtx::Edge { .. } => None,
        })
        .map(Cow::Owned))
    }
}

#[test]
fn native_search_uses_target_hooks_only_when_options_are_requested() -> AnyResult<()> {
    let graph = graph()?;
    let hooks = Arc::new(AtomicUsize::new(0));
    let run = SearchOptions {
        start_nodes: vec![NodeId(0)],
        parallel: false,
        ..Default::default()
    };
    let baseline = graph.search(HookSpy(Arc::clone(&hooks)), run.clone())?;
    assert_eq!(baseline.paths.len(), 3);
    assert_eq!(hooks.load(Ordering::Relaxed), 0);
    let tuned = graph.search(
        HookSpy(Arc::clone(&hooks)),
        optimized(run.clone(), TargetOptions::default()),
    )?;
    assert_eq!(tuned.paths, baseline.paths);
    assert!(hooks.swap(0, Ordering::Relaxed) > 0);
    let mut stream = graph.search_batches(HookSpy(Arc::clone(&hooks)), run, 1)?;
    let mut count = 0;
    for batch in stream.by_ref() {
        count += batch?.len();
    }
    assert_eq!(count, 3);
    assert_eq!(hooks.load(Ordering::Relaxed), 0);
    Ok(())
}

#[test]
fn first_search_honors_optimization_options_and_keeps_canonical_result() -> AnyResult<()> {
    let graph = graph()?;
    let hooks = Arc::new(AtomicUsize::new(0));
    let run = SearchOptions {
        start_nodes: vec![NodeId(0)],
        parallel: true,
        ..Default::default()
    };
    let expected = graph.search_first(HookSpy(Arc::clone(&hooks)), run.clone())?;
    assert_eq!(hooks.load(Ordering::Relaxed), 0);
    let options = TargetOptions {
        reverse: true,
        ..Default::default()
    };
    let actual = graph.search_first(HookSpy(Arc::clone(&hooks)), optimized(run, options))?;
    assert_eq!(actual.path, expected.path);
    assert!(hooks.load(Ordering::Relaxed) > 0);
    Ok(())
}

#[derive(Clone, Copy)]
struct K;
impl Kernel for K {
    type State = u64;
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<u64, rxgraph::GraphError> {
        Ok(0)
    }
    fn transition(&self, cx: &EdgeCtx<'_, u64>) -> Result<Transition<u64>, rxgraph::GraphError> {
        let n = cx.state() + (cx.edge_id().0 as u64) + 1;
        Ok(if cx.dest_id() == rxgraph::NodeId(4) {
            Transition::Reject
        } else if cx.dest_id() == rxgraph::NodeId(3)
            || (cx.src_id() == rxgraph::NodeId(2) && cx.dest_id() == rxgraph::NodeId(1))
        {
            Transition::Complete(n)
        } else {
            Transition::Continue(n)
        })
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &TargetCtx<'_, u64>,
    ) -> Result<Option<Cow<'a, [NodeId]>>, rxgraph::GraphError> {
        Ok((match cx {
            TargetCtx::Start { .. } => Some(vec![rxgraph::NodeId(1), rxgraph::NodeId(3)]),
            TargetCtx::Edge {
                edge, child: None, ..
            } if edge.dest_id() == rxgraph::NodeId(4) => Some(vec![]),
            TargetCtx::Edge {
                edge, child: None, ..
            } if edge.dest_id() == rxgraph::NodeId(3) => Some(vec![rxgraph::NodeId(3)]),
            TargetCtx::Edge {
                edge, child: None, ..
            } if edge.src_id() == rxgraph::NodeId(2) && edge.dest_id() == rxgraph::NodeId(1) => {
                Some(vec![rxgraph::NodeId(1)])
            }
            _ => None,
        })
        .map(Cow::Owned))
    }
}
fn graph() -> AnyResult<ColumnarGraph> {
    Ok(Graph::from_arrow(
        record_batch!(("id", UInt64, [0, 1, 2, 3, 4]))?,
        record_batch!(
            ("id", UInt64, [0, 1, 2, 3, 4, 5, 6]),
            ("src", UInt64, [0, 0, 0, 1, 1, 2, 2]),
            ("dest", UInt64, [1, 2, 4, 2, 3, 1, 3])
        )?,
    )?)
}
#[test]
fn targeted_eager_matches_ordinary_search_with_cycles_and_intermediate_targets() -> AnyResult<()> {
    let graph = graph()?;
    for strategy in [
        TraversalStrategy::DepthFirst,
        TraversalStrategy::BreadthFirst,
    ] {
        for visits in [1, 2] {
            for history in [false, true] {
                for limit in [None, Some(0), Some(1), Some(2), Some(20)] {
                    let run = SearchOptions {
                        start_nodes: vec![NodeId(0)],
                        strategy,
                        parallel: false,
                        max_depth: Some(6),
                        max_visits_per_node: visits,
                        intermediate_states: history,
                        max_paths: limit,
                        ..Default::default()
                    };
                    let expected = graph.search(K, run.clone())?.paths;
                    for reverse in [false, true] {
                        for release_expanded in [false, true] {
                            let options = TargetOptions {
                                reverse,
                                release_expanded,
                            };
                            let actual = graph.search(K, optimized(run.clone(), options))?.paths;
                            assert_eq!(
                                actual, expected,
                                "{strategy:?} visits={visits} history={history} limit={limit:?} reverse={reverse} release={release_expanded}"
                            );
                            let mut stream =
                                graph.search_batches(K, optimized(run.clone(), options), 1)?;
                            let mut streamed = Vec::new();
                            for batch in stream.by_ref() {
                                streamed.extend(batch?);
                            }
                            assert_eq!(streamed, expected);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

struct Count(Arc<AtomicUsize>);
impl Kernel for Count {
    type State = ();
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<(), rxgraph::GraphError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn transition(&self, _: &EdgeCtx<'_, ()>) -> Result<Transition<()>, rxgraph::GraphError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(Transition::Complete(()))
    }
    fn possible_targets<'a>(
        &'a self,
        _: &TargetCtx<'_, ()>,
    ) -> Result<Option<Cow<'a, [NodeId]>>, rxgraph::GraphError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(Some(Cow::Owned(vec![rxgraph::NodeId(3)])))
    }
}
#[test]
fn reverse_stream_is_lazy_and_zero_limit_does_no_kernel_work() -> AnyResult<()> {
    let graph = graph()?;
    let calls = Arc::new(AtomicUsize::new(0));
    let run = SearchOptions {
        start_nodes: vec![NodeId(0)],
        max_paths: Some(0),
        ..Default::default()
    };
    let options = TargetOptions {
        reverse: true,
        release_expanded: false,
    };
    let mut stream = graph.search_batches(
        Count(Arc::clone(&calls)),
        optimized(run.clone(), options),
        1,
    )?;
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert!(stream.next().is_none());
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert!(
        graph
            .search(Count(Arc::clone(&calls)), optimized(run, options))?
            .paths
            .is_empty()
    );
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    Ok(())
}

struct Reconverging(Arc<AtomicUsize>);
impl Kernel for Reconverging {
    type State = u64;
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<u64, rxgraph::GraphError> {
        Ok(0)
    }
    fn transition(&self, cx: &EdgeCtx<'_, u64>) -> Result<Transition<u64>, rxgraph::GraphError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        let state = if cx.src_id() == rxgraph::NodeId(0) {
            cx.dest_id().0 as u64
        } else {
            *cx.state()
        };
        Ok(
            if cx.dest_id() == rxgraph::NodeId(3) || cx.dest_id() == rxgraph::NodeId(4) {
                if (cx.dest_id().0 as u64) == state + 2 {
                    Transition::Complete(state)
                } else {
                    Transition::Reject
                }
            } else {
                Transition::Continue(state)
            },
        )
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &TargetCtx<'_, u64>,
    ) -> Result<Option<Cow<'a, [NodeId]>>, rxgraph::GraphError> {
        Ok((match cx {
            TargetCtx::Start { .. } => Some(vec![rxgraph::NodeId(3), rxgraph::NodeId(4)]),
            TargetCtx::Edge {
                edge, child: None, ..
            } if edge.src_id() == rxgraph::NodeId(0) => {
                Some(vec![rxgraph::NodeId(edge.dest_id().0 + 2)])
            }
            _ => None,
        })
        .map(Cow::Owned))
    }
}
impl MemoizableKernel for Reconverging {
    type Key = u64;
    fn state_key(&self, state: &u64) -> u64 {
        *state
    }
}
#[test]
fn reverse_intersects_each_reconverging_paths_own_target_bound() -> AnyResult<()> {
    let graph = Graph::from_arrow(
        record_batch!(("id", UInt64, [0, 1, 2, 3, 4, 5]))?,
        record_batch!(
            ("id", UInt64, [0, 1, 2, 3, 4, 5]),
            ("src", UInt64, [0, 0, 1, 2, 5, 5]),
            ("dest", UInt64, [1, 2, 5, 5, 3, 4])
        )?,
    )?;
    for strategy in [
        TraversalStrategy::DepthFirst,
        TraversalStrategy::BreadthFirst,
    ] {
        let run = SearchOptions {
            start_nodes: vec![NodeId(0)],
            strategy,
            parallel: false,
            ..Default::default()
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let expected = graph
            .search(Reconverging(Arc::clone(&calls)), run.clone())?
            .paths;
        calls.store(0, Ordering::Relaxed);
        let paths = graph
            .search(
                Reconverging(Arc::clone(&calls)),
                optimized(
                    run,
                    TargetOptions {
                        reverse: true,
                        release_expanded: false,
                    },
                ),
            )?
            .paths;
        assert_eq!(paths, expected);
        assert_eq!(paths.len(), 2);
        assert_eq!(calls.load(Ordering::Relaxed), 6);
    }
    Ok(())
}

#[test]
fn target_refinement_composes_with_memoization() -> AnyResult<()> {
    let graph = Graph::from_arrow(
        record_batch!(("id", UInt64, [0, 1, 2, 3, 4, 5]))?,
        record_batch!(
            ("id", UInt64, [0, 1, 2, 3, 4, 5]),
            ("src", UInt64, [0, 0, 1, 2, 5, 5]),
            ("dest", UInt64, [1, 2, 5, 5, 3, 4])
        )?,
    )?;
    let options = TargetOptions {
        reverse: true,
        release_expanded: false,
    };
    for strategy in [
        TraversalStrategy::DepthFirst,
        TraversalStrategy::BreadthFirst,
    ] {
        let run = SearchOptions {
            start_nodes: vec![NodeId(0); 8],
            strategy,
            parallel: false,
            ..Default::default()
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let expected = graph
            .search(
                Reconverging(Arc::clone(&calls)),
                optimized(run.clone(), options),
            )?
            .paths;
        let baseline = calls.swap(0, Ordering::Relaxed);
        let paths = graph
            .search(
                Reconverging(Arc::clone(&calls)).memoized(128),
                optimized(run, options),
            )?
            .paths;
        assert_eq!(paths, expected);
        assert_eq!(paths.len(), 16);
        assert!(calls.load(Ordering::Relaxed) < baseline);
    }
    Ok(())
}

struct ManyTargets;
impl Kernel for ManyTargets {
    type State = ();
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<(), rxgraph::GraphError> {
        Ok(())
    }
    fn transition(&self, _: &EdgeCtx<'_, ()>) -> Result<Transition<()>, rxgraph::GraphError> {
        Ok(Transition::Complete(()))
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &TargetCtx<'_, ()>,
    ) -> Result<Option<Cow<'a, [NodeId]>>, rxgraph::GraphError> {
        Ok((if matches!(cx, TargetCtx::Start { .. }) {
            Some((1..=10).map(rxgraph::NodeId).collect())
        } else {
            None
        })
        .map(Cow::Owned))
    }
}
#[test]
fn many_targets_use_conservative_reverse_fallback() -> AnyResult<()> {
    let graph = Graph::from_arrow(
        record_batch!(("id", UInt64, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]))?,
        record_batch!(
            ("id", UInt64, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
            ("src", UInt64, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            ("dest", UInt64, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        )?,
    )?;
    let run = SearchOptions {
        start_nodes: vec![NodeId(0)],
        parallel: false,
        ..Default::default()
    };
    let expected = graph.search(ManyTargets, run.clone())?.paths;
    let actual = graph
        .search(
            ManyTargets,
            optimized(
                run,
                TargetOptions {
                    reverse: true,
                    ..Default::default()
                },
            ),
        )?
        .paths;
    assert_eq!(actual, expected);
    assert_eq!(actual.len(), 10);
    Ok(())
}

struct EmptyTargets(Arc<AtomicUsize>);
impl Kernel for EmptyTargets {
    type State = ();
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<(), rxgraph::GraphError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn transition(&self, _: &EdgeCtx<'_, ()>) -> Result<Transition<()>, rxgraph::GraphError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(Transition::Complete(()))
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &TargetCtx<'_, ()>,
    ) -> Result<Option<Cow<'a, [NodeId]>>, rxgraph::GraphError> {
        Ok((if matches!(cx, TargetCtx::Start { .. }) {
            Some(vec![])
        } else {
            None
        })
        .map(Cow::Owned))
    }
}
#[test]
fn empty_initial_targets_skip_exact_kernel_work() -> AnyResult<()> {
    let graph = graph()?;
    for strategy in [
        TraversalStrategy::DepthFirst,
        TraversalStrategy::BreadthFirst,
    ] {
        for reverse in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let run = SearchOptions {
                start_nodes: vec![NodeId(0)],
                strategy,
                parallel: false,
                ..Default::default()
            };
            let options = TargetOptions {
                reverse,
                ..Default::default()
            };
            assert!(
                graph
                    .search(EmptyTargets(Arc::clone(&calls)), optimized(run, options))?
                    .paths
                    .is_empty()
            );
            assert_eq!(calls.load(Ordering::Relaxed), 0);
        }
    }
    Ok(())
}

struct PreOnly;
impl Kernel for PreOnly {
    type State = u64;
    fn initial_state(
        &self,
        graph: &ColumnarGraph,
        start: NodeId,
    ) -> Result<u64, rxgraph::GraphError> {
        K.initial_state(graph, start)
    }
    fn transition(&self, cx: &EdgeCtx<'_, u64>) -> Result<Transition<u64>, rxgraph::GraphError> {
        K.transition(cx)
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &TargetCtx<'_, u64>,
    ) -> Result<Option<Cow<'a, [NodeId]>>, rxgraph::GraphError> {
        match cx {
            TargetCtx::Start { .. } => Ok(Some(Cow::Borrowed(&[
                rxgraph::NodeId(1),
                rxgraph::NodeId(3),
            ]))),
            TargetCtx::Edge { child, .. } => {
                assert!(child.is_none(), "post-transition hook must be skipped");
                Ok(None)
            }
        }
    }
    fn targets_depend_on_child_state(&self) -> bool {
        false
    }
}

#[test]
fn child_independent_bounds_skip_post_transition_hooks() -> AnyResult<()> {
    let graph = graph()?;
    let run = SearchOptions {
        start_nodes: vec![NodeId(0)],
        parallel: false,
        ..Default::default()
    };
    let expected = graph.search(K, run.clone())?.paths;
    let run = run.clone().with_optimizations(TargetOptions {
        reverse: true,
        ..Default::default()
    });
    assert_eq!(graph.search(PreOnly, run)?.paths, expected);
    Ok(())
}
