use anyhow::Result as AnyResult;
use rxgraph::{Graph, GraphId, SearchOptions, Transition, native};
use std::result::Result;

#[test]
fn build_and_search_without_arrow() -> AnyResult<()> {
    let graph = Graph::from_parts(
        ["isolated", "dest", "src"],
        [("first", "src", "dest"), ("parallel", "src", "dest")],
    )?;
    assert_eq!(graph.node_count(), 3);
    assert_eq!(graph.edge_count(), 2);
    assert_eq!(
        graph.bfs("isolated", None)?,
        [GraphId::Str("isolated".into())]
    );

    let result = graph.search_with(
        (),
        |cx| {
            Ok(if cx.dest_id() == Some(GraphId::from("dest")) {
                Transition::Complete(())
            } else {
                Transition::Continue(())
            })
        },
        SearchOptions {
            parallel: false,
            ..SearchOptions::new(["src"])
        },
    )?;
    assert_eq!(result.paths[0].edges, [GraphId::Str("first".into())]);
    assert_eq!(result.paths[1].edges, [GraphId::Str("parallel".into())]);
    Ok(())
}

#[test]
fn from_edges_validates_ids_and_references() -> AnyResult<()> {
    assert_eq!(
        Graph::from_parts([] as [u64; 0], [] as [(u64, u64, u64); 0])?.node_count(),
        0
    );
    assert!(Graph::from_parts([1_u64, 1], []).is_err());
    assert!(Graph::from_parts([1_u64], [(5, 1, 1), (5, 1, 1)]).is_err());
    assert!(Graph::from_parts([1_u64], [(5, 1, 2)]).is_err());
    assert!(Graph::from_parts([GraphId::Str("a".into()), GraphId::U64(1)], []).is_err());
    Ok(())
}

struct Weight(u64);
struct Cost;

impl rxgraph::Kernel for Cost {
    type Node = ();
    type Edge = Weight;
    type State = u64;
    type Error = rxgraph::GraphError;

    fn initial_state(&self, _: &native::StartCtx<'_, (), Weight>) -> Result<u64, Self::Error> {
        Ok(0)
    }

    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, (), Weight, u64>,
    ) -> Result<Transition<u64>, Self::Error> {
        Ok(Transition::Complete(cx.state() + cx.edge()?.0))
    }
}

#[test]
fn borrowed_payloads_are_row_aligned_and_outlive_the_stream() -> AnyResult<()> {
    let graph = Graph::from_parts([10_u64, 20, 30], [(7, 20, 30), (8, 10, 20)])?;
    let weights = [Weight(5), Weight(9)];
    assert!(
        graph
            .with_store((&[(), (), ()][..], &weights[..1]))
            .is_err()
    );
    let view = graph.with_store((&[(), (), ()][..], &weights[..]))?;
    let options = SearchOptions::new([10_u64]);
    let result = view.search(Cost, options.clone())?;
    let first = view.search_first(Cost, options.clone())?.path.unwrap();
    let streamed = {
        let mut stream = view.search_batches(Cost, options, 1)?;
        stream.next().unwrap()?.pop().unwrap()
    };

    for path in [&result.paths[0], &first, &streamed] {
        assert_eq!(path.state, 9);
        assert_eq!(path.edges[0].id, Some(GraphId::U64(8)));
        assert!(std::ptr::eq(path.edges[0].payload, &weights[1]));
    }
    Ok(())
}

#[test]
fn custom_graph_store_can_supply_and_prefetch_payloads() -> AnyResult<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct Store {
        weight: Weight,
        prefetches: Arc<AtomicUsize>,
    }
    impl native::GraphStore for Store {
        type Node = ();
        type Edge = Weight;

        fn node(&self, _: rxgraph::NodeIndex) -> Result<&(), rxgraph::GraphError> {
            Ok(&())
        }

        fn edge(&self, _: rxgraph::EdgeIndex) -> Result<&Weight, rxgraph::GraphError> {
            Ok(&self.weight)
        }

        fn prefetches_outgoing(&self) -> bool {
            true
        }

        fn prefetch_payloads(
            &self,
            _: &Graph,
            sources: &[rxgraph::NodeIndex],
        ) -> Result<(), rxgraph::GraphError> {
            self.prefetches.fetch_add(sources.len(), Ordering::Relaxed);
            Ok(())
        }
    }

    let topology = Graph::from_parts([1_u64, 2], [(10, 1, 2)])?;
    let prefetches = Arc::new(AtomicUsize::new(0));
    let graph = topology.with_store(Store {
        weight: Weight(12),
        prefetches: Arc::clone(&prefetches),
    })?;
    let result = graph.search(Cost, SearchOptions::new([1_u64]))?;
    assert_eq!(result.paths[0].state, 12);
    assert!(prefetches.load(Ordering::Relaxed) > 0);
    Ok(())
}

#[test]
fn row_graph_owns_ids_and_payloads_in_input_order() -> AnyResult<()> {
    let graph = {
        let source = String::from("source");
        let target = String::from("target");
        Graph::from_parts(
            [(target.as_str(), ()), (source.as_str(), ())],
            [("trip", source.as_str(), target.as_str(), Weight(9))],
        )?
    };

    let result = graph.search(Cost, SearchOptions::new(["source"]))?;
    assert_eq!(
        graph.bfs("source", None)?,
        [GraphId::Str("source".into()), GraphId::Str("target".into())]
    );
    let path = &result.paths[0];
    assert_eq!(path.state, 9);
    assert_eq!(path.nodes[1].id, Some(GraphId::Str("target".into())));
    assert_eq!(path.edges[0].id, Some(GraphId::Str("trip".into())));
    assert_eq!(path.edges[0].payload.0, 9);
    Ok(())
}

#[test]
fn typed_graph_mutations_keep_ids_and_payloads_aligned() -> AnyResult<()> {
    let mut graph = Graph::from_parts(
        [(10_u64, ()), (20, ()), (30, ())],
        [(7, 20, 30, Weight(5)), (8, 10, 20, Weight(9))],
    )?;
    graph.add_node(Some(40_u64.into()), ());
    graph.add_edge(Some(9_u64.into()), 20_u64, 40_u64, Weight(11))?;
    graph.add_edge(Some(9_u64.into()), 20_u64, 40_u64, Weight(12))?;
    graph.add_node(Some(10_u64.into()), ());
    assert_eq!(graph.remove_edge(7_u64)?.unwrap().0, 5);
    assert_eq!(
        graph.search(Cost, SearchOptions::new([20_u64]))?.paths[0].state,
        12
    );
    graph.remove_node(10_u64)?;
    assert_eq!(
        graph.search(Cost, SearchOptions::new([20_u64]))?.paths[0].state,
        12
    );
    assert_eq!(graph.edge_count(), 1);
    Ok(())
}

#[test]
fn empty_typed_graph_accepts_string_ids() -> AnyResult<()> {
    let mut graph = Graph::new::<(), Weight>()?;
    graph.add_node(Some("start".into()), ());
    graph.add_node(Some("end".into()), ());
    graph.add_edge(Some("route".into()), "start", "end", Weight(7))?;
    assert_eq!(
        graph.search(Cost, SearchOptions::new(["start"]))?.paths[0].state,
        7
    );
    let destination = graph.node_index("end").unwrap();
    let index = graph.reach_index(rxgraph::ReachSpec {
        sets: vec![(1, vec![destination.into()])],
        skip_edge: None,
    })?;
    assert!(index.reaches(&graph, 1, graph.node_index("start").unwrap())?);
    graph.add_node(Some("other".into()), ());
    assert!(index.reaches(&graph, 1, 0).is_err());
    Ok(())
}

impl TryFrom<rxgraph::ArrowRow<'_>> for Weight {
    type Error = rxgraph::GraphError;

    fn try_from(row: rxgraph::ArrowRow<'_>) -> Result<Self, Self::Error> {
        assert!(!row.has("id"));
        assert!(!row.has("src_id"));
        Ok(Self(
            row.u64("weight")?
                .ok_or_else(|| anyhow::anyhow!("missing weight"))?,
        ))
    }
}

#[test]
fn one_kernel_searches_eager_and_lazy_payloads() -> AnyResult<()> {
    use arrow::array::record_batch;
    use parquet::arrow::ArrowWriter;
    use std::{
        fs::{self, File},
        time::{SystemTime, UNIX_EPOCH},
    };

    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("rxgraph-rust-api-{}-{stamp}", std::process::id()));
    fs::create_dir(&dir)?;
    let nodes_path = dir.join("nodes.parquet");
    let edges_path = dir.join("edges.parquet");
    let nodes = record_batch!(("id", Utf8, ["target", "start", "elsewhere"]))?;
    let edges = record_batch!(
        ("id", Utf8, ["trip", "unreachable"]),
        ("src_id", Utf8, ["start", "elsewhere"]),
        ("dest_id", Utf8, ["target", "target"]),
        ("weight", UInt64, vec![Some(9), None])
    )?;
    for (path, batch) in [(&nodes_path, nodes), (&edges_path, edges)] {
        let mut writer = ArrowWriter::try_new(File::create(path)?, batch.schema(), None)?;
        writer.write(&batch)?;
        writer.close()?;
    }

    let eager = Graph::from_parts(
        [("target", ()), ("start", ()), ("elsewhere", ())],
        [("trip", "start", "target", Weight(9))],
    )?;
    let lazy = Graph::from_parquet_lazy::<(), Weight>(&nodes_path, &edges_path)?;
    let options = SearchOptions::new(["start"]);
    let eager_result = eager.search(Cost, options.clone())?;
    let mut stream = lazy.search_batches(Cost, options.clone(), 4)?;
    assert_eq!(stream.stats().lazy_payload_read_calls, 0);
    assert_eq!(stream.stats().materialized_edge_payloads, 0);
    let lazy_paths = stream.next().transpose()?.unwrap();
    assert_eq!(stream.stats().materialized_edge_payloads, 1);
    assert_eq!(stream.stats().lazy_payload_requested_rows, 1);
    stream.close();
    assert!(stream.next().is_none());

    let lazy_first = lazy.search_first(Cost, options)?.path.unwrap();
    for path in [&eager_result.paths[0], &lazy_paths[0], &lazy_first] {
        assert_eq!(path.state, 9);
        assert_eq!(path.edges[0].id, Some(GraphId::Str("trip".into())));
        assert_eq!(path.edges[0].payload.0, 9);
    }
    let shared = Graph::from_parquet_lazy::<(), Weight>(&nodes_path, &edges_path)?;
    let barrier = std::sync::Barrier::new(8);
    std::thread::scope(|scope| -> AnyResult<()> {
        let workers: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| -> AnyResult<()> {
                    barrier.wait();
                    let result = shared.search(Cost, SearchOptions::new(["start"]))?;
                    assert_eq!(result.paths[0].state, 9);
                    Ok(())
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap()?;
        }
        Ok(())
    })?;
    assert_eq!(
        shared
            .search(Cost, SearchOptions::new(["start"]))?
            .stats
            .lazy_payload_read_calls,
        1
    );

    drop(stream);
    drop(lazy);
    drop(shared);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn search_options_own_borrowed_string_ids() -> AnyResult<()> {
    let graph = Graph::from_parts(["start", "end"], [("edge", "start", "end")])?;
    let options = {
        let start = String::from("start");
        SearchOptions::new([start.as_str()])
    };
    assert_eq!(
        graph
            .search_with((), |_| Ok(Transition::Complete(())), options)?
            .paths[0]
            .nodes,
        [GraphId::from("start"), GraphId::from("end")]
    );
    Ok(())
}

#[test]
fn typed_context_uses_graph_ids_and_explicit_indexes() -> AnyResult<()> {
    let graph = Graph::from_parts(
        [("start", ()), ("end", ())],
        [("route", "start", "end", ())],
    )?;
    let mut seen = false;
    graph.bfs_with("start", None, |cx| {
        assert_eq!(cx.src_index(), rxgraph::NodeIndex(0));
        assert_eq!(cx.dest_index(), rxgraph::NodeIndex(1));
        assert_eq!(cx.edge_index(), rxgraph::EdgeIndex(0));
        assert_eq!(cx.src_id().unwrap(), Some(GraphId::from("start")));
        assert_eq!(cx.dest_id().unwrap(), Some(GraphId::from("end")));
        assert_eq!(cx.edge_id().unwrap(), Some(GraphId::from("route")));
        seen = true;
    })?;
    assert!(seen);
    Ok(())
}
