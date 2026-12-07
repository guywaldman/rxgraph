use rxgraph::{
    Evaluation, Graph, GraphError, NodeIndex, SearchOptions, TargetOptions, Transition,
    TraversalStrategy,
    plugin::{ColumnarEdgeCtx, ColumnarKernel, ColumnarTargetCtx, MemoizableKernel},
};
use std::{borrow::Cow, result::Result};

struct DepthKernel;
impl ColumnarKernel for DepthKernel {
    type State = ();
    fn initial_state(&self, _: &Graph, _: NodeIndex) -> Result<(), GraphError> {
        Ok(())
    }
    fn transition(&self, cx: &ColumnarEdgeCtx<'_, ()>) -> Result<Transition<()>, GraphError> {
        Ok(if cx.dest_index() == rxgraph::NodeIndex(2) {
            if cx.depth() == 3 {
                Transition::Complete(())
            } else {
                Transition::Reject
            }
        } else {
            Transition::Continue(())
        })
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &ColumnarTargetCtx<'_, ()>,
    ) -> Result<Option<Cow<'a, [NodeIndex]>>, GraphError> {
        if let ColumnarTargetCtx::Edge { edge, .. } = cx {
            assert!(edge.depth() >= 1);
        }
        Ok(Some(Cow::Borrowed(&[rxgraph::NodeIndex(2)])))
    }
}
impl MemoizableKernel for DepthKernel {
    type Key = ();
    fn state_key(&self, _: &()) {}
}

#[test]
fn depth_is_correct_through_memoization_and_lazy_replay() -> Result<(), Box<dyn std::error::Error>>
{
    let graph = Graph::from_parts([0_u64, 1, 2], [(0, 0, 1), (1, 1, 0), (2, 0, 2)])?;
    for strategy in [
        TraversalStrategy::BreadthFirst,
        TraversalStrategy::DepthFirst,
    ] {
        let run = SearchOptions {
            max_depth: Some(3),
            max_visits_per_node: 2,
            strategy,
            parallel: false,
            ..SearchOptions::new([0_u64])
        };
        assert_eq!(
            graph
                .search_memoized(DepthKernel, run.clone(), 32)?
                .paths
                .len(),
            1
        );
        assert_eq!(
            graph
                .search(DepthKernel.memoized(32), run.clone())?
                .paths
                .len(),
            1
        );
        for evaluation in [Evaluation::Incremental, Evaluation::Lazy] {
            let optimized = run.clone().with_optimizations(TargetOptions {
                evaluation,
                reverse: true,
                release_expanded: true,
            });
            let result = graph.search(DepthKernel.memoized(32), optimized.clone())?;
            assert_eq!(result.paths.len(), 1);
            assert_eq!(result.paths[0].nodes.len(), 4);
            assert_eq!(
                graph
                    .search_batches(DepthKernel.memoized(32), optimized, 1)?
                    .collect::<Result<Vec<_>, _>>()?
                    .len(),
                1
            );
        }
    }
    Ok(())
}

#[test]
fn depth_reaches_native_kernels_and_target_hooks() -> Result<(), Box<dyn std::error::Error>> {
    use rxgraph::{EdgeCtx, Kernel, StartCtx, TargetCtx};
    struct Native;
    impl Kernel for Native {
        type Node = u64;
        type Edge = ();
        type State = ();
        type Error = GraphError;
        fn initial_state(&self, _: &StartCtx<'_, u64, ()>) -> Result<(), GraphError> {
            Ok(())
        }
        fn transition(
            &self,
            cx: &EdgeCtx<'_, '_, u64, (), ()>,
        ) -> Result<Transition<()>, GraphError> {
            Ok(if *cx.dest()? == 2 {
                if cx.depth() == 3 {
                    Transition::Complete(())
                } else {
                    Transition::Reject
                }
            } else {
                Transition::Continue(())
            })
        }
        fn possible_targets<'a>(
            &'a self,
            cx: &TargetCtx<'a, u64, (), ()>,
        ) -> Result<Option<Cow<'a, [NodeIndex]>>, GraphError> {
            if let TargetCtx::Edge { edge, .. } = cx {
                assert!(edge.depth() >= 1);
            }
            Ok(Some(Cow::Borrowed(&[rxgraph::NodeIndex(2)])))
        }
    }
    let graph = Graph::from_parts(
        [(0_u64, 0_u64), (1, 1), (2, 2)],
        [(0, 0, 1, ()), (1, 1, 0, ()), (2, 0, 2, ())],
    )?;
    for evaluation in [Evaluation::Incremental, Evaluation::Lazy] {
        let run = SearchOptions {
            max_depth: Some(3),
            max_visits_per_node: 2,
            parallel: false,
            ..SearchOptions::new([0_u64])
        }
        .with_optimizations(TargetOptions {
            evaluation,
            reverse: true,
            release_expanded: true,
        });
        assert_eq!(graph.search(Native, run.clone())?.paths.len(), 1);
        assert_eq!(
            graph
                .search_batches(Native, run, 1)?
                .collect::<Result<Vec<_>, _>>()?
                .len(),
            1
        );
    }
    Ok(())
}

#[test]
fn depth_is_correct_in_parallel_traversal() -> Result<(), Box<dyn std::error::Error + Send + Sync>>
{
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    pool.install(|| {
        let graph = Graph::from_parts([0_u64, 1, 2], [(0, 0, 1), (1, 1, 0), (2, 0, 2)])?;
        for strategy in [
            TraversalStrategy::BreadthFirst,
            TraversalStrategy::DepthFirst,
        ] {
            let run = SearchOptions {
                start_nodes: vec![0_u64.into(); 512],
                strategy,
                max_depth: Some(3),
                max_visits_per_node: 2,
                parallel: true,
                ..Default::default()
            };
            let result = graph.search(DepthKernel, run.clone())?;
            assert_eq!(result.paths.len(), 512);
            assert!(result.stats.parallel_edges > 0);
            let paths = graph
                .search_batches(DepthKernel, run, 17)?
                .collect::<Result<Vec<_>, _>>()?;
            assert_eq!(paths.into_iter().flatten().count(), 512);
        }
        Ok(())
    })
}
