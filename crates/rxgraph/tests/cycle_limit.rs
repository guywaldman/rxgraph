use std::{collections::HashSet, result::Result};

use rxgraph::{
    EdgeCtx, Evaluation, Graph, GraphError, GraphId, ImplicitGraph, Kernel, NodeIndex,
    SearchOptions, StartCtx, TargetOptions, Transition, TraversalStrategy,
    plugin::{ColumnarEdgeCtx, ColumnarKernel, MemoizableKernel},
};

struct ColumnarGoal;
impl ColumnarKernel for ColumnarGoal {
    type State = ();
    fn initial_state(&self, _: &Graph, _: NodeIndex) -> Result<(), GraphError> {
        Ok(())
    }
    fn transition(&self, cx: &ColumnarEdgeCtx<'_, ()>) -> Result<Transition<()>, GraphError> {
        Ok(if cx.dest_index() == rxgraph::NodeIndex(2) {
            Transition::Complete(())
        } else {
            Transition::Continue(())
        })
    }
}

impl MemoizableKernel for ColumnarGoal {
    type Key = ();
    fn state_key(&self, _: &()) {}
}

struct NativeGoal;
impl Kernel for NativeGoal {
    type Node = u64;
    type Edge = ();
    type State = ();
    type Error = GraphError;
    fn initial_state(&self, _: &StartCtx<'_, u64, ()>) -> Result<(), GraphError> {
        Ok(())
    }
    fn transition(&self, cx: &EdgeCtx<'_, '_, u64, (), ()>) -> Result<Transition<()>, GraphError> {
        Ok(if *cx.dest()? == 2 {
            Transition::Complete(())
        } else {
            Transition::Continue(())
        })
    }
}

fn options(limit: Option<usize>, strategy: TraversalStrategy, parallel: bool) -> SearchOptions {
    SearchOptions {
        start_nodes: vec![0_u64.into()],
        max_depth: Some(7),
        max_visits_per_node: usize::MAX,
        max_visits_per_cycle: limit,
        strategy,
        parallel,
        ..Default::default()
    }
}

fn graph() -> Graph {
    Graph::from_parts([0_u64, 1, 2], [(0, 0, 1), (1, 1, 0), (2, 0, 2)]).unwrap()
}

#[test]
fn limits_completions_and_streams_match_eager_in_both_strategies()
-> Result<(), Box<dyn std::error::Error>> {
    let graph = graph();
    for strategy in [
        TraversalStrategy::BreadthFirst,
        TraversalStrategy::DepthFirst,
    ] {
        for (limit, expected) in [(Some(0), 1), (Some(1), 2), (Some(2), 3), (None, 4)] {
            let run = options(limit, strategy, false);
            let result = graph.search(ColumnarGoal, run.clone())?;
            assert_eq!(result.paths.len(), expected, "{strategy:?}, {limit:?}");
            let eager: HashSet<_> = result.paths.iter().map(|path| path.nodes.clone()).collect();
            let batches = graph.search_batches(ColumnarGoal, run, 1)?;
            let streamed: HashSet<_> = batches
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .map(|path| path.nodes)
                .collect();
            assert_eq!(streamed, eager);
        }
    }
    Ok(())
}

#[test]
fn rotations_count_as_one_cycle_without_counting_overlapping_laps()
-> Result<(), Box<dyn std::error::Error>> {
    let graph = Graph::from_parts([0_u64, 1, 2], [(0, 0, 1), (1, 1, 0), (2, 1, 2)])?;
    let result = graph.search(
        ColumnarGoal,
        options(Some(1), TraversalStrategy::BreadthFirst, false),
    )?;
    let paths: HashSet<_> = result.paths.iter().map(|path| path.nodes.clone()).collect();
    assert_eq!(
        paths,
        HashSet::from([
            vec![GraphId::U64(0), GraphId::U64(1), GraphId::U64(2)],
            vec![
                GraphId::U64(0),
                GraphId::U64(1),
                GraphId::U64(0),
                GraphId::U64(1),
                GraphId::U64(2)
            ],
        ])
    );
    Ok(())
}

#[test]
fn self_loops_are_cycles_and_can_be_limited_to_zero() -> Result<(), Box<dyn std::error::Error>> {
    let graph = Graph::from_parts([0_u64, 1, 2], [(0, 0, 0), (1, 0, 2)])?;
    for (limit, expected) in [(Some(0), 1), (Some(1), 2), (Some(2), 3)] {
        let result = graph.search(
            ColumnarGoal,
            options(limit, TraversalStrategy::BreadthFirst, false),
        )?;
        assert_eq!(result.paths.len(), expected);
    }
    Ok(())
}

#[test]
fn cycles_using_parallel_edges_have_independent_limits() -> Result<(), Box<dyn std::error::Error>> {
    let graph = Graph::from_parts([0_u64, 1, 2], [(0, 0, 1), (1, 0, 1), (2, 1, 0), (3, 0, 2)])?;
    let result = graph.search(
        ColumnarGoal,
        options(Some(1), TraversalStrategy::BreadthFirst, false),
    )?;
    let edges: HashSet<_> = result.paths.iter().map(|path| path.edges.clone()).collect();
    let edge_ids = |ids: &[u64]| ids.iter().copied().map(GraphId::U64).collect::<Vec<_>>();
    assert!(edges.contains(&edge_ids(&[0, 2, 1, 2, 3])));
    assert!(!edges.contains(&edge_ids(&[0, 2, 0, 2, 3])));
    Ok(())
}

#[test]
fn native_and_implicit_search_apply_the_same_limit() -> Result<(), Box<dyn std::error::Error>> {
    let typed = Graph::from_parts(
        [(0_u64, 0_u64), (1, 1), (2, 2)],
        [(0, 0, 1, ()), (1, 1, 0, ()), (2, 0, 2, ())],
    )?;
    let run = options(Some(1), TraversalStrategy::BreadthFirst, false);
    assert_eq!(typed.search(NativeGoal, run.clone())?.paths.len(), 2);
    let graph = ImplicitGraph::new(|&node: &u64| {
        Ok(match node {
            0 => vec![1, 2],
            1 => vec![0],
            _ => vec![],
        })
    });
    let run = SearchOptions {
        start_nodes: vec![],
        ..run
    };
    assert_eq!(graph.search([0], NativeGoal, run)?.paths.len(), 2);
    Ok(())
}

#[test]
fn per_node_limit_still_applies_when_cycle_limit_is_set() -> Result<(), Box<dyn std::error::Error>>
{
    let graph = graph();
    let run = SearchOptions {
        max_visits_per_node: 1,
        ..options(Some(2), TraversalStrategy::BreadthFirst, false)
    };
    assert_eq!(graph.search(ColumnarGoal, run)?.paths.len(), 1);
    Ok(())
}

#[test]
fn parallel_search_and_streams_enforce_cycle_limit()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    pool.install(|| {
        let graph = graph();
        for strategy in [
            TraversalStrategy::BreadthFirst,
            TraversalStrategy::DepthFirst,
        ] {
            let mut run = options(Some(1), strategy, true);
            run.start_nodes = vec![0_u64.into(); 512];
            let eager = graph.search(ColumnarGoal, run.clone())?;
            assert_eq!(eager.paths.len(), 1024);
            assert!(eager.stats.parallel_edges > 0);
            let mut stream = graph.search_batches(ColumnarGoal, run, 37)?;
            let mut count = 0;
            for batch in stream.by_ref() {
                count += batch?.len();
            }
            assert_eq!(count, 1024);
            assert!(stream.stats().parallel_edges > 0);
        }
        Ok(())
    })
}

#[test]
fn target_optimizations_and_memoization_preserve_cycle_limits()
-> Result<(), Box<dyn std::error::Error>> {
    let graph = graph();
    let run = options(Some(1), TraversalStrategy::BreadthFirst, false);
    assert_eq!(
        graph
            .search_memoized(ColumnarGoal, run.clone(), 128)?
            .paths
            .len(),
        2
    );
    for evaluation in [Evaluation::Incremental, Evaluation::Lazy] {
        let run = run.clone().with_optimizations(TargetOptions {
            evaluation,
            ..Default::default()
        });
        assert_eq!(graph.search(ColumnarGoal, run.clone())?.paths.len(), 2);
        let paths = graph
            .search_batches(ColumnarGoal, run, 1)?
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(paths.into_iter().flatten().count(), 2);
    }
    Ok(())
}
