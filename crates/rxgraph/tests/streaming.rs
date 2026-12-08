use anyhow::Result as AnyResult;
use arrow::array::record_batch;
use rxgraph::ColumnarGraph;
use rxgraph::plugin::ColumnarEdgeCtx as EdgeCtx;
use rxgraph::plugin::ColumnarKernel as Kernel;
use rxgraph::plugin::TypedSource;
use rxgraph::{
    plugin::{RunKernel, TypedKernel, TypedPayloadCache, boxed_run, boxed_typed_run},
    *,
};
use std::result::Result;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[derive(Clone)]
struct Count {
    calls: Arc<AtomicUsize>,
    fail: bool,
}
impl Kernel for Count {
    type State = u64;
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<u64, rxgraph::GraphError> {
        Ok(0)
    }
    fn transition(&self, cx: &EdgeCtx<'_, u64>) -> Result<Transition<u64>, rxgraph::GraphError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.fail && cx.dest_id() == NodeId(2) {
            return Err(rxgraph::GraphError::message(
                "intentional transition failure",
            ));
        }
        Ok(Transition::Complete(cx.state() + 1))
    }
}
fn graph() -> ColumnarGraph {
    Graph::from_arrow(
        record_batch!(("id", UInt64, [0, 1, 2, 3])).unwrap(),
        record_batch!(
            ("id", UInt64, [0, 1, 2]),
            ("src", UInt64, [0, 0, 0]),
            ("dest", UInt64, [1, 2, 3])
        )
        .unwrap(),
    )
    .unwrap()
}
fn run(strategy: TraversalStrategy, parallel: bool) -> SearchOptions {
    SearchOptions {
        start_nodes: vec![NodeId(0)],
        strategy,
        parallel,
        ..Default::default()
    }
}
#[test]
fn pulls_are_lazy_and_returned_paths_survive_close() -> AnyResult<()> {
    let graph = graph();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut stream = graph.search_batches(
        Count {
            calls: Arc::clone(&calls),
            fail: false,
        },
        run(TraversalStrategy::DepthFirst, false),
        1,
    )?;
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let first = stream.next().unwrap()?;
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    stream.close();
    assert!(stream.next().is_none());
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(first[0].nodes, vec![NodeId(0), NodeId(1)]);
    assert_eq!(stream.stats().stopped_paths, 1);
    Ok(())
}
#[test]
fn errors_terminate_after_previously_delivered_results() -> AnyResult<()> {
    let graph = graph();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut stream = graph.search_batches(
        Count { calls, fail: true },
        run(TraversalStrategy::BreadthFirst, false),
        1,
    )?;
    assert_eq!(stream.next().unwrap()?.len(), 1);
    assert!(
        stream
            .next()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("intentional")
    );
    assert!(stream.next().is_none());
    Ok(())
}
#[test]
fn serial_order_global_limits_and_history() -> AnyResult<()> {
    let graph = graph();
    for strategy in [
        TraversalStrategy::DepthFirst,
        TraversalStrategy::BreadthFirst,
    ] {
        for parallel in [false, true] {
            for limit in [0, 1, 2, 3, 4, 64] {
                for size in [1, 2, 1024] {
                    let kernel = Count {
                        calls: Arc::new(AtomicUsize::new(0)),
                        fail: false,
                    };
                    let mut run = run(strategy, parallel);
                    run.max_paths = Some(limit);
                    run.intermediate_states = true;
                    let expected = graph.search(kernel.clone(), run.clone())?;
                    let mut stream = graph.search_batches(kernel, run, size)?;
                    let mut paths = vec![];
                    for batch in stream.by_ref() {
                        let batch = batch?;
                        assert!(!batch.is_empty() && batch.len() <= size);
                        paths.extend(batch);
                    }
                    assert_eq!(paths, expected.paths);
                    assert_eq!(paths.len(), limit.min(3));
                    assert_eq!(stream.stats().stopped_paths, paths.len());
                    for path in paths {
                        assert_eq!(path.intermediate_states, Some(vec![0, 1]));
                    }
                }
            }
        }
    }
    Ok(())
}
#[test]
fn parallel_workers_obey_one_global_limit() -> AnyResult<()> {
    let graph = graph();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    pool.install(|| -> AnyResult<()> {
        for strategy in [
            TraversalStrategy::DepthFirst,
            TraversalStrategy::BreadthFirst,
        ] {
            let mut run = run(strategy, true);
            run.start_nodes = vec![NodeId(0); 1024];
            run.max_paths = Some(73);
            let mut stream = graph.search_batches(
                Count {
                    calls: Arc::new(AtomicUsize::new(0)),
                    fail: false,
                },
                run,
                7,
            )?;
            let mut n = 0;
            for batch in stream.by_ref() {
                let batch = batch?;
                assert!(batch.len() <= 7);
                n += batch.len();
            }
            assert_eq!(n, 73);
            assert!(stream.stats().parallel_edges > 0);
        }
        Ok(())
    })
}

#[test]
fn deadline_interrupts_active_serial_and_parallel_searches() -> AnyResult<()> {
    use std::time::Duration;

    struct SlowFirstEdge<'a>(&'a AtomicUsize);
    impl Kernel for SlowFirstEdge<'_> {
        type State = ();
        fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<(), rxgraph::GraphError> {
            Ok(())
        }
        fn transition(&self, _: &EdgeCtx<'_, ()>) -> Result<Transition<()>, rxgraph::GraphError> {
            if self.0.fetch_add(1, Ordering::Relaxed) == 0 {
                std::thread::sleep(Duration::from_millis(40));
            }
            Ok(Transition::Reject)
        }
    }

    let graph = graph();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    pool.install(|| {
        for strategy in [
            TraversalStrategy::BreadthFirst,
            TraversalStrategy::DepthFirst,
        ] {
            for parallel in [false, true] {
                let calls = AtomicUsize::new(0);
                let run = SearchOptions {
                    start_nodes: vec![NodeId(0); 8192],
                    timeout: Some(Duration::from_millis(20)),
                    ..run(strategy, parallel)
                };
                let err = graph.search(SlowFirstEdge(&calls), run).unwrap_err();
                assert!(err.is::<SearchTimeout>());
                assert!(calls.load(Ordering::Relaxed) < 8192 * 3);
            }
        }
    });
    Ok(())
}
#[test]
fn custom_eager_only_runner_rejects_streaming() -> AnyResult<()> {
    struct Eager;
    impl RunKernel for Eager {
        fn run(
            &self,
            _: &ColumnarGraph,
            _: SearchOptions,
        ) -> Result<SearchResult, rxgraph::GraphError> {
            Ok(SearchResult {
                paths: vec![],
                stats: Default::default(),
            })
        }
    }
    assert!(
        Eager
            .stream(Arc::new(graph()), SearchOptions::default())
            .is_err()
    );
    Ok(())
}
#[test]
fn native_store_cursor_retains_borrowed_payloads() -> AnyResult<()> {
    use rxgraph::native;
    struct Native;
    impl native::Kernel for Native {
        type Node = ();
        type Edge = ();
        type State = usize;
        type Error = rxgraph::GraphError;
        fn initial_state(&self, _: &native::StartCtx<'_, (), ()>) -> Result<usize, Self::Error> {
            Ok(0)
        }
        fn transition(
            &self,
            cx: &native::EdgeCtx<'_, '_, (), (), usize>,
        ) -> Result<Transition<usize>, Self::Error> {
            Ok(Transition::Complete(cx.state() + 1))
        }
    }
    let graph = graph();
    let nodes = vec![(); 4];
    let edges = vec![(); 3];
    let store = graph.with_store((nodes.as_slice(), edges.as_slice()))?;
    let mut stream =
        native::search_batches(&store, Native, run(TraversalStrategy::DepthFirst, false), 2)?;
    let first = stream.next().unwrap()?;
    assert_eq!(first.len(), 2);
    assert_eq!(stream.next().unwrap()?.len(), 1);
    assert!(stream.next().is_none());
    drop(stream);
    assert_eq!(first[0].nodes[1].id, NodeId(1));
    Ok(())
}

#[test]
fn boxed_stream_close_releases_graph_ownership() -> AnyResult<()> {
    let graph = Arc::new(graph());
    let calls = Arc::new(AtomicUsize::new(0));
    let runner = boxed_run(Count {
        calls: Arc::clone(&calls),
        fail: false,
    });
    let mut stream = runner.stream(
        Arc::clone(&graph),
        run(TraversalStrategy::DepthFirst, false),
    )?;
    assert_eq!(Arc::strong_count(&graph), 2);
    stream.close();
    assert_eq!(Arc::strong_count(&graph), 1);
    assert!(stream.next_batch(1)?.is_none());
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    // Scalar state cannot be encoded as an object: this failure must also release ownership.
    let mut stream = runner.stream(
        Arc::clone(&graph),
        run(TraversalStrategy::DepthFirst, false),
    )?;
    assert!(stream.next_batch(1).is_err());
    assert_eq!(Arc::strong_count(&graph), 1);
    assert!(stream.next_batch(1)?.is_none());
    Ok(())
}

#[test]
fn typed_plugin_encoding_does_not_clone_result_states() -> AnyResult<()> {
    use rxgraph::native;
    #[derive(serde::Serialize)]
    struct State {
        value: u64,
        #[serde(skip)]
        clones: Arc<AtomicUsize>,
    }
    impl Clone for State {
        fn clone(&self) -> Self {
            self.clones.fetch_add(1, Ordering::Relaxed);
            Self {
                value: self.value,
                clones: Arc::clone(&self.clones),
            }
        }
    }
    #[derive(Clone)]
    struct Typed(Arc<AtomicUsize>);
    impl TypedKernel for Typed {}

    impl native::Kernel for Typed {
        type Node = ();
        type Edge = ();
        type State = State;
        type Error = rxgraph::GraphError;
        fn initial_state(&self, _: &native::StartCtx<'_, (), ()>) -> Result<State, Self::Error> {
            Ok(State {
                value: 0,
                clones: Arc::clone(&self.0),
            })
        }
        fn transition(
            &self,
            cx: &native::EdgeCtx<'_, '_, (), (), State>,
        ) -> Result<Transition<State>, Self::Error> {
            Ok(Transition::Complete(State {
                value: cx.state().value + 1,
                clones: Arc::clone(&self.0),
            }))
        }
    }
    let graph = Arc::new(graph());
    let clones = Arc::new(AtomicUsize::new(0));
    let runner = boxed_typed_run(Typed(Arc::clone(&clones)));
    let mut run = run(TraversalStrategy::DepthFirst, false);
    run.intermediate_states = true;
    let eager = runner.run(&graph, TypedSource::Arrow, run.clone())?;
    let mut stream = runner.stream(
        Arc::clone(&graph),
        TypedSource::Cached(&TypedPayloadCache::default()),
        run,
    )?;
    let mut index = 0;
    while let Some(batch) = stream.next_batch(1)? {
        assert_eq!(batch.paths[0].state, eager.paths[index].state);
        assert_eq!(
            batch.paths[0].intermediate_states,
            eager.paths[index].intermediate_states
        );
        index += 1;
    }
    assert_eq!(index, 3);
    assert_eq!(clones.load(Ordering::Relaxed), 0);
    Ok(())
}
