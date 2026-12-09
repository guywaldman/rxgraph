use rxgraph::ColumnarGraph;
use std::{borrow::Cow, cell::Cell, collections::HashSet, result::Result};

use rxgraph::{
    EdgeCtx, Graph, GraphError, ImplicitGraph, Kernel, NodeId, SearchOptions, StartCtx,
    TargetOptions, Transition, TraversalStrategy,
    plugin::{ColumnarEdgeCtx, ColumnarKernel, ColumnarTargetCtx as TargetCtx, MemoizableKernel},
};

#[derive(Clone, Copy)]
struct YieldKernel;

impl ColumnarKernel for YieldKernel {
    type State = usize;
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<usize, GraphError> {
        Ok(0)
    }
    fn transition(&self, cx: &ColumnarEdgeCtx<'_, usize>) -> Result<Transition<usize>, GraphError> {
        let state = cx.state() + 1;
        Ok(if cx.dest_id() == NodeId(3) {
            Transition::Complete(state)
        } else {
            Transition::Yield(state)
        })
    }
    fn possible_targets<'a>(
        &'a self,
        _: &TargetCtx<'_, usize>,
    ) -> Result<Option<Cow<'a, [NodeId]>>, GraphError> {
        Ok(Some(Cow::Borrowed(&[NodeId(1), NodeId(2), NodeId(3)])))
    }
}
impl MemoizableKernel for YieldKernel {
    type Key = usize;
    fn state_key(&self, state: &usize) -> usize {
        *state
    }
}

struct NativeYield;
impl Kernel for NativeYield {
    type Node = u64;
    type Edge = ();
    type State = usize;
    type Error = GraphError;
    fn initial_state(&self, _: &StartCtx<'_, u64, ()>) -> Result<usize, GraphError> {
        Ok(0)
    }
    fn transition(
        &self,
        cx: &EdgeCtx<'_, '_, u64, (), usize>,
    ) -> Result<Transition<usize>, GraphError> {
        let state = cx.state() + 1;
        Ok(if *cx.dest()? == 3 {
            Transition::Complete(state)
        } else {
            Transition::Yield(state)
        })
    }
}
fn graph() -> ColumnarGraph {
    Graph::from_parts([(), (), (), ()], [(0_usize, 1_usize), (1, 2), (2, 3)]).unwrap()
}
fn options(strategy: TraversalStrategy, parallel: bool) -> SearchOptions {
    SearchOptions {
        start_nodes: vec![NodeId(0)],
        strategy,
        parallel,
        intermediate_states: true,
        ..Default::default()
    }
}

#[test]
fn yield_keeps_expanding_with_snapshots_limits_and_streaming()
-> Result<(), Box<dyn std::error::Error>> {
    let graph = graph();
    for strategy in [
        TraversalStrategy::BreadthFirst,
        TraversalStrategy::DepthFirst,
    ] {
        for parallel in [false, true] {
            let run = options(strategy, parallel);
            let result = graph.search(YieldKernel, run.clone())?;
            assert_eq!(
                result.paths.iter().map(|p| p.state).collect::<Vec<_>>(),
                [1, 2, 3]
            );
            assert_eq!(
                result
                    .paths
                    .iter()
                    .map(|p| p.intermediate_states.clone().unwrap())
                    .collect::<Vec<_>>(),
                [vec![0, 1], vec![0, 1, 2], vec![0, 1, 2, 3]]
            );
            assert_eq!(result.stats.stopped_paths, 1);
            let batches = graph
                .search_batches(YieldKernel, run.clone(), 1)?
                .collect::<Result<Vec<_>, _>>()?;
            assert_eq!(
                batches
                    .into_iter()
                    .flatten()
                    .map(|p| p.state)
                    .collect::<Vec<_>>(),
                [1, 2, 3]
            );
            let capped = SearchOptions {
                max_paths: Some(2),
                ..run.clone()
            };
            let result = graph.search(YieldKernel, capped.clone())?;
            assert_eq!(
                result.paths.iter().map(|p| p.state).collect::<Vec<_>>(),
                [1, 2]
            );
            assert_eq!(result.stats.stopped_paths, 0);
            assert_eq!(
                graph
                    .search_batches(YieldKernel, capped, 1)?
                    .collect::<Result<Vec<_>, _>>()?
                    .len(),
                2
            );
            let depth = SearchOptions {
                max_depth: Some(2),
                ..run.clone()
            };
            assert_eq!(
                graph
                    .search(YieldKernel, depth)?
                    .paths
                    .iter()
                    .map(|p| p.state)
                    .collect::<Vec<_>>(),
                [1, 2]
            );
            assert_eq!(graph.search_first(YieldKernel, run)?.path.unwrap().state, 1);
        }
    }
    Ok(())
}

#[test]
fn target_and_memo_optimizations_keep_yielded_paths() -> Result<(), Box<dyn std::error::Error>> {
    let graph = graph();
    let run = options(TraversalStrategy::BreadthFirst, false);
    let memo = graph.search_memoized(YieldKernel, run.clone(), 32)?;
    assert_eq!(
        memo.paths.iter().map(|p| p.state).collect::<Vec<_>>(),
        [1, 2, 3]
    );
    let repeated = SearchOptions {
        start_nodes: vec![NodeId(0), NodeId(0)],
        ..run.clone()
    };
    let memoized = graph.search(YieldKernel.memoized(32), repeated)?;
    assert_eq!(
        memoized.paths.iter().map(|p| p.state).collect::<Vec<_>>(),
        [1, 1, 2, 2, 3, 3]
    );
    let run = run.clone().with_optimizations(TargetOptions {
        reverse: true,
        release_expanded: true,
    });
    assert_eq!(
        graph
            .search(YieldKernel, run.clone())?
            .paths
            .iter()
            .map(|p| p.state)
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert_eq!(
        graph
            .search_batches(YieldKernel, run, 1)?
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .map(|p| p.state)
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    Ok(())
}

#[test]
fn typed_and_implicit_native_kernels_yield() -> Result<(), Box<dyn std::error::Error>> {
    let graph = Graph::from_parts(
        [0_u64, 1, 2, 3],
        [(0_usize, 1_usize, ()), (1, 2, ()), (2, 3, ())],
    )?;
    let run = options(TraversalStrategy::DepthFirst, false);
    assert_eq!(
        graph
            .search(NativeYield, run.clone())?
            .paths
            .iter()
            .map(|p| p.state)
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert_eq!(
        graph
            .search_batches(NativeYield, run.clone(), 1)?
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .map(|p| p.state)
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    let calls = Cell::new(0);
    let implicit = ImplicitGraph::new(|&node: &u64| {
        calls.set(calls.get() + 1);
        Ok(if node < 3 { vec![node + 1] } else { vec![] })
    });
    let run = SearchOptions {
        start_nodes: vec![],
        ..run
    };
    let mut stream = implicit.search_batches([0], NativeYield, run, 1)?;
    assert_eq!(stream.next().unwrap()?.len(), 1);
    assert_eq!(
        calls.get(),
        1,
        "the next node must not be queried before the next pull"
    );
    assert_eq!(stream.collect::<Result<Vec<_>, _>>()?.len(), 2);
    Ok(())
}

#[test]
fn parallel_batches_enforce_global_limit_for_yields()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    pool.install(|| {
        let graph = graph();
        for strategy in [
            TraversalStrategy::DepthFirst,
            TraversalStrategy::BreadthFirst,
        ] {
            let run = SearchOptions {
                start_nodes: vec![NodeId(0); 512],
                max_paths: Some(1000),
                ..options(strategy, true)
            };
            let result = graph.search(YieldKernel, run.clone())?;
            assert_eq!(result.paths.len(), 1000);
            assert!(result.stats.parallel_edges > 0);
            let batches = graph
                .search_batches(YieldKernel, run, 7)?
                .collect::<Result<Vec<_>, _>>()?;
            assert_eq!(batches.iter().map(Vec::len).sum::<usize>(), 1000);
            assert!(batches.iter().all(|b| b.len() <= 7));
        }
        Ok(())
    })
}

#[test]
fn yield_and_complete_remain_distinct_with_revisits() -> Result<(), Box<dyn std::error::Error>> {
    let graph = Graph::from_parts([(), (), (), ()], [(0_usize, 1_usize), (1, 0), (0, 3)])?;
    let run = SearchOptions {
        max_visits_per_node: 3,
        max_visits_per_cycle: Some(1),
        max_depth: Some(5),
        ..options(TraversalStrategy::BreadthFirst, false)
    };
    let paths: HashSet<_> = graph
        .search(YieldKernel, run)?
        .paths
        .into_iter()
        .map(|p| p.nodes)
        .collect();
    assert!(paths.contains(&vec![NodeId(0), NodeId(1), NodeId(0), NodeId(3)]));
    assert!(!paths.contains(&vec![NodeId(0), NodeId(1), NodeId(0), NodeId(1), NodeId(0)]));
    Ok(())
}

#[test]
fn typed_plugin_yields_in_eager_and_streaming_searches() -> Result<(), Box<dyn std::error::Error>> {
    use rxgraph::plugin::{TypedKernel, TypedSource, boxed_typed_run};
    use std::sync::Arc;

    #[derive(Clone, serde::Serialize)]
    struct State {
        depth: usize,
    }
    #[derive(Clone)]
    struct Typed;
    impl TypedKernel for Typed {}
    impl Kernel for Typed {
        type Node = ();
        type Edge = ();
        type State = State;
        type Error = GraphError;
        fn initial_state(&self, _: &StartCtx<'_, (), ()>) -> Result<State, GraphError> {
            Ok(State { depth: 0 })
        }
        fn transition(
            &self,
            cx: &EdgeCtx<'_, '_, (), (), State>,
        ) -> Result<Transition<State>, GraphError> {
            let state = State {
                depth: cx.state().depth + 1,
            };
            Ok(if cx.dest_id() == NodeId(3) {
                Transition::Complete(state)
            } else {
                Transition::Yield(state)
            })
        }
    }
    let graph = Arc::new(graph());
    let runner = boxed_typed_run(Typed);
    let run = options(TraversalStrategy::DepthFirst, false);
    let eager = runner.run(&graph, TypedSource::Arrow, run.clone())?;
    let mut stream = runner.stream(Arc::clone(&graph), TypedSource::Arrow, run)?;
    let mut paths = Vec::new();
    while let Some(batch) = stream.next_batch(1)? {
        paths.extend(batch.paths);
    }
    assert_eq!(paths.len(), 3);
    assert_eq!(
        paths
            .iter()
            .map(|p| (&p.nodes, &p.state))
            .collect::<Vec<_>>(),
        eager
            .paths
            .iter()
            .map(|p| (&p.nodes, &p.state))
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn yielding_typed_kernel_reads_parquet_payloads() -> Result<(), Box<dyn std::error::Error>> {
    use arrow::array::record_batch;
    use parquet::arrow::ArrowWriter;
    use rxgraph::{
        ArrowRow,
        plugin::{ParquetPaths, PayloadField, TypedKernel, TypedSource, boxed_typed_run},
    };
    use std::{
        fs::File,
        sync::Arc,
        time::{SystemTime, UNIX_EPOCH},
    };

    struct Cost(u64);
    impl TryFrom<ArrowRow<'_>> for Cost {
        type Error = GraphError;
        fn try_from(row: ArrowRow<'_>) -> Result<Self, GraphError> {
            Ok(Self(row.u64("cost")?.unwrap_or(0)))
        }
    }
    #[derive(Clone, serde::Serialize)]
    struct State {
        total: u64,
    }
    #[derive(Clone)]
    struct Typed;
    impl TypedKernel for Typed {
        fn edge_fields(&self) -> Vec<PayloadField> {
            vec![PayloadField::new("cost")]
        }
    }
    impl Kernel for Typed {
        type Node = ();
        type Edge = Cost;
        type State = State;
        type Error = GraphError;
        fn initial_state(&self, _: &StartCtx<'_, (), Cost>) -> Result<State, GraphError> {
            Ok(State { total: 0 })
        }
        fn transition(
            &self,
            cx: &EdgeCtx<'_, '_, (), Cost, State>,
        ) -> Result<Transition<State>, GraphError> {
            let state = State {
                total: cx.state().total + cx.edge()?.0,
            };
            Ok(if cx.dest_id() == NodeId(3) {
                Transition::Complete(state)
            } else {
                Transition::Yield(state)
            })
        }
    }
    let nodes = record_batch!(("id", UInt64, [0, 1, 2, 3]))?;
    let edges = record_batch!(
        ("id", UInt64, [0, 1, 2]),
        ("src", UInt64, [0, 1, 2]),
        ("dest", UInt64, [1, 2, 3]),
        ("cost", UInt64, [2, 3, 5])
    )?;
    let root = std::env::temp_dir().join(format!(
        "rxgraph-yield-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    std::fs::create_dir(&root)?;
    let paths = ParquetPaths {
        nodes: root.join("nodes.parquet"),
        edges: root.join("edges.parquet"),
    };
    for (path, batch) in [(&paths.nodes, &nodes), (&paths.edges, &edges)] {
        let mut writer = ArrowWriter::try_new(File::create(path)?, batch.schema(), None)?;
        writer.write(batch)?;
        writer.close()?;
    }
    let graph = Arc::new(Graph::from_parquet(
        paths.nodes.clone(),
        paths.edges.clone(),
    )?);
    let runner = boxed_typed_run(Typed);
    let run = options(TraversalStrategy::DepthFirst, false);
    let eager = runner.run(&graph, TypedSource::Arrow, run.clone())?;
    assert_eq!(eager.paths.len(), 3);
    let mut stream = runner.stream(Arc::clone(&graph), TypedSource::Arrow, run)?;
    let mut yielded = Vec::new();
    while let Some(batch) = stream.next_batch(1)? {
        yielded.extend(batch.paths);
    }
    assert_eq!(
        yielded
            .iter()
            .map(|p| (&p.nodes, &p.state))
            .collect::<Vec<_>>(),
        eager
            .paths
            .iter()
            .map(|p| (&p.nodes, &p.state))
            .collect::<Vec<_>>()
    );
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn serial_traversals_match_independent_multigraph_oracle() -> Result<(), Box<dyn std::error::Error>>
{
    use rxgraph::GraphPath;

    const EDGES: [(usize, usize); 10] = [
        (0, 1),
        (1, 0),
        (0, 1),
        (2, 2),
        (1, 2),
        (2, 0),
        (0, 0),
        (2, 3),
        (1, 3),
        (0, 2),
    ];
    const MAX_DEPTH: usize = 4;

    // Low bits track visited nodes; the remaining bits encode the edge sequence.
    fn transition(state: u64, edge: usize, dest: usize) -> Transition<u64> {
        let seen = state & 15;
        let next = ((state >> 4) * 11 + edge as u64 + 1) << 4 | seen | (1 << dest);
        if dest == 3 {
            Transition::Complete(next)
        } else if (edge + seen.count_ones() as usize) % 3 == 1 {
            Transition::Continue(next)
        } else {
            Transition::Yield(next)
        }
    }

    fn enumerate(path: &GraphPath<u64>, output: &mut Vec<GraphPath<u64>>) {
        for (edge, &(src, dest)) in EDGES.iter().enumerate() {
            if NodeId(src) != *path.nodes.last().unwrap()
                || path
                    .nodes
                    .iter()
                    .filter(|&&node| node == NodeId(dest))
                    .count()
                    >= 2
            {
                continue;
            }
            let (state, emit, complete) = match transition(path.state, edge, dest) {
                Transition::Continue(state) => (state, false, false),
                Transition::Yield(state) => (state, true, false),
                Transition::Complete(state) => (state, true, true),
                Transition::Reject => unreachable!(),
            };
            let mut child = path.clone();
            child.nodes.push(NodeId(dest));
            child.edges.push(NodeId(edge));
            child.state = state;
            child.intermediate_states.as_mut().unwrap().push(state);
            if emit {
                output.push(child.clone());
            }
            if !complete && child.edges.len() < MAX_DEPTH {
                enumerate(&child, output);
            }
        }
    }

    let graph = Graph::from_parts([(), (), (), ()], EDGES)?;
    let mut dfs = Vec::new();
    enumerate(
        &GraphPath {
            nodes: vec![NodeId(0)],
            edges: vec![],
            state: 1,
            intermediate_states: Some(vec![1]),
        },
        &mut dfs,
    );
    for strategy in [
        TraversalStrategy::DepthFirst,
        TraversalStrategy::BreadthFirst,
    ] {
        let mut expected = dfs.clone();
        if matches!(strategy, TraversalStrategy::BreadthFirst) {
            expected.sort_by_key(|path| path.edges.len());
        }
        for history in [false, true] {
            let mut expected = expected.clone();
            if !history {
                for path in &mut expected {
                    path.intermediate_states = None;
                }
            }
            for limit in [Some(0), Some(1), Some(2), Some(5), Some(12), None] {
                let run = SearchOptions {
                    start_nodes: vec![NodeId(0)],
                    strategy,
                    parallel: false,
                    max_depth: Some(MAX_DEPTH),
                    max_visits_per_node: 2,
                    max_paths: limit,
                    intermediate_states: history,
                    ..Default::default()
                };
                let actual = graph
                    .search_with(
                        1_u64,
                        |cx| Ok(transition(*cx.state(), cx.edge_id().0, cx.dest_id().0)),
                        run,
                    )?
                    .paths;
                let count = limit.unwrap_or(expected.len()).min(expected.len());
                assert_eq!(
                    actual,
                    expected[..count],
                    "{strategy:?}, history={history}, limit={limit:?}"
                );
            }
        }
    }
    Ok(())
}
