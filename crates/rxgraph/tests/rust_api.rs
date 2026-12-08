use anyhow::Result as AnyResult;
use rxgraph::ColumnarGraph;
use rxgraph::{Graph, NodeId, SearchOptions, Transition, native};
use std::result::Result;

#[test]
fn build_and_search_without_arrow() -> AnyResult<()> {
    let graph = Graph::from_parts([(), (), ()], [(2_usize, 1_usize), (2, 1)])?;
    assert_eq!((graph.node_count(), graph.edge_count()), (3, 2));
    assert_eq!(graph.bfs(NodeId(0), None)?, [NodeId(0)]);
    let result = graph.search_with(
        (),
        |cx| {
            Ok(if cx.dest_id() == NodeId(1) {
                Transition::Complete(())
            } else {
                Transition::Continue(())
            })
        },
        SearchOptions {
            parallel: false,
            ..SearchOptions::new([NodeId(2)])
        },
    )?;
    assert_eq!(result.paths[0].edges, [NodeId(0)]);
    assert_eq!(result.paths[1].edges, [NodeId(1)]);
    Ok(())
}

#[test]
fn from_parts_validates_references() -> AnyResult<()> {
    assert_eq!(
        Graph::from_parts([] as [(); 0], [] as [(usize, usize); 0])?.node_count(),
        0
    );
    assert!(Graph::from_parts([()], [(0_usize, 1_usize)]).is_err());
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
    let graph = Graph::from_parts([(), (), ()], [(1_usize, 2_usize), (0, 1)])?;
    let weights = [Weight(5), Weight(9)];
    assert!(
        graph
            .with_store((&[(), (), ()][..], &weights[..1]))
            .is_err()
    );
    let view = graph.with_store((&[(), (), ()][..], &weights[..]))?;
    let options = SearchOptions::new([NodeId(0)]);
    let result = view.search(Cost, options.clone())?;
    let first = view.search_first(Cost, options.clone())?.path.unwrap();
    let streamed = {
        let mut stream = view.search_batches(Cost, options, 1)?;
        stream.next().unwrap()?.pop().unwrap()
    };

    for path in [&result.paths[0], &first, &streamed] {
        assert_eq!(path.state, 9);
        assert_eq!(path.edges[0].id, NodeId(1));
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

        fn node(&self, _: NodeId) -> Result<&(), rxgraph::GraphError> {
            Ok(&())
        }

        fn edge(&self, _: NodeId) -> Result<&Weight, rxgraph::GraphError> {
            Ok(&self.weight)
        }

        fn prefetches_outgoing(&self) -> bool {
            true
        }

        fn prefetch_payloads(
            &self,
            _: &ColumnarGraph,
            sources: &[NodeId],
        ) -> Result<(), rxgraph::GraphError> {
            self.prefetches.fetch_add(sources.len(), Ordering::Relaxed);
            Ok(())
        }
    }

    let topology = Graph::from_parts([(), ()], [(0_usize, 1_usize)])?;
    let prefetches = Arc::new(AtomicUsize::new(0));
    let graph = topology.with_store(Store {
        weight: Weight(12),
        prefetches: Arc::clone(&prefetches),
    })?;
    let result = graph.search(Cost, SearchOptions::new([NodeId(0)]))?;
    assert_eq!(result.paths[0].state, 12);
    assert!(prefetches.load(Ordering::Relaxed) > 0);
    Ok(())
}

#[test]
fn row_graph_assigns_ids_and_payloads_in_input_order() -> AnyResult<()> {
    let graph = Graph::from_parts([(), ()], [(1_usize, 0_usize, Weight(9))])?;
    let result = graph.search(Cost, SearchOptions::new([NodeId(1)]))?;
    assert_eq!(graph.bfs(NodeId(1), None)?, [NodeId(1), NodeId(0)]);
    let path = &result.paths[0];
    assert_eq!(path.state, 9);
    assert_eq!(path.nodes[1].id, NodeId(0));
    assert_eq!(path.edges[0].id, NodeId(0));
    assert_eq!(path.edges[0].payload.0, 9);
    Ok(())
}

#[test]
fn typed_graph_mutations_keep_ids_and_payloads_aligned() -> AnyResult<()> {
    let mut graph = Graph::from_parts(
        [(), (), ()],
        [(1_usize, 2_usize, Weight(5)), (0, 1, Weight(9))],
    )?;
    let added = graph.add_node(());
    graph.add_edge(NodeId(1), added, Weight(12))?;
    assert_eq!(graph.remove_edge(NodeId(0))?.unwrap().0, 5);
    assert_eq!(
        graph.search(Cost, SearchOptions::new([NodeId(1)]))?.paths[0].state,
        12
    );
    graph.remove_node(NodeId(0))?;
    assert_eq!(
        graph.search(Cost, SearchOptions::new([NodeId(0)]))?.paths[0].state,
        12
    );
    assert_eq!(graph.edge_count(), 1);
    Ok(())
}

#[test]
fn typed_graphs_use_local_ids_and_invalidate_reach_indexes() -> AnyResult<()> {
    let mut graph = Graph::<(), Weight>::new()?;
    let start = graph.add_node(());
    let end = graph.add_node(());
    graph.add_edge(start, end, Weight(7))?;
    assert_eq!(
        graph.search(Cost, SearchOptions::new([start]))?.paths[0].state,
        7
    );
    let index = graph.reach_index(rxgraph::ReachSpec {
        sets: vec![(1, vec![end])],
        skip_edge: None,
    })?;
    assert!(index.reaches(&graph, 1, start)?);
    graph.add_node(());
    assert!(index.reaches(&graph, 1, start).is_err());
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
    let nodes = record_batch!(("id", UInt64, [0, 1, 2]))?;
    let edges = record_batch!(
        ("id", UInt64, [0, 1]),
        ("src_id", UInt64, [1, 2]),
        ("dest_id", UInt64, [0, 0]),
        ("weight", UInt64, vec![Some(9), None])
    )?;
    for (path, batch) in [(&nodes_path, nodes), (&edges_path, edges)] {
        let mut writer = ArrowWriter::try_new(File::create(path)?, batch.schema(), None)?;
        writer.write(&batch)?;
        writer.close()?;
    }

    let eager = Graph::from_parts([(), (), ()], [(1_usize, 0_usize, Weight(9))])?;
    let lazy = Graph::from_parquet_lazy::<(), Weight>(&nodes_path, &edges_path)?;
    let options = SearchOptions::new([NodeId(1)]);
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
        assert_eq!(path.edges[0].id, NodeId(0));
        assert_eq!(path.edges[0].payload.0, 9);
    }
    let shared = Graph::from_parquet_lazy::<(), Weight>(&nodes_path, &edges_path)?;
    let barrier = std::sync::Barrier::new(8);
    std::thread::scope(|scope| -> AnyResult<()> {
        let workers: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| -> AnyResult<()> {
                    barrier.wait();
                    let result = shared.search(Cost, SearchOptions::new([NodeId(1)]))?;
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
            .search(Cost, SearchOptions::new([NodeId(1)]))?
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
fn typed_context_uses_graph_local_ids() -> AnyResult<()> {
    let graph = Graph::from_parts([(), ()], [(0_usize, 1_usize, ())])?;
    let mut seen = false;
    graph.bfs_with(NodeId(0), None, |cx| {
        assert_eq!(
            (cx.src_id(), cx.dest_id(), cx.edge_id()),
            (NodeId(0), NodeId(1), NodeId(0))
        );
        seen = true;
        false
    })?;
    assert!(seen);
    Ok(())
}
