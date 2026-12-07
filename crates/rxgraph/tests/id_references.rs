use arrow::array::record_batch;
use rxgraph::{Graph, GraphId, ReachSpec, SearchOptions, Transition};

#[test]
fn ids_identify_rows_across_graph_operations() -> Result<(), rxgraph::GraphError> {
    let nodes = record_batch!(
        ("id", UInt64, [0, 1, 2]),
        ("value", UInt64, [100, 200, 300])
    )
    .unwrap();
    let edges = record_batch!(
        ("id", UInt64, [0, 1]),
        ("src", UInt64, [0, 1]),
        ("dest", UInt64, [1, 2]),
        ("weight", UInt64, [7, 9])
    )
    .unwrap();
    let graph = Graph::from_arrow(nodes, edges)?;
    assert_eq!(
        graph.bfs(GraphId(0), None)?,
        [GraphId(0), GraphId(1), GraphId(2)]
    );
    assert_eq!(
        graph.dfs(GraphId(0), None)?,
        [GraphId(0), GraphId(1), GraphId(2)]
    );
    assert_eq!(
        graph.shortest_path(GraphId(0), GraphId(2))?,
        Some(vec![GraphId(0), GraphId(1), GraphId(2)])
    );
    assert_eq!(
        graph.ancestors_many(&[GraphId(2)])?,
        [GraphId(1), GraphId(0)]
    );
    assert_eq!(
        graph.descendants_many(&[GraphId(0)])?,
        [GraphId(1), GraphId(2)]
    );
    assert_eq!(graph.node_at(GraphId(0))?.u64("value")?, Some(100));
    assert_eq!(graph.node_at(GraphId(1))?.u64("value")?, Some(200));
    assert_eq!(graph.edge_at(GraphId(1))?.u64("weight")?, Some(9));
    assert!(graph.node_at(GraphId(3)).is_err());
    assert!(graph.edge_at(GraphId(2)).is_err());
    let result = graph.search_with(
        (),
        |cx| {
            assert_eq!(cx.src()?.u64("value")?, Some(100));
            assert_eq!(cx.dest()?.u64("value")?, Some(200));
            assert_eq!(cx.edge()?.u64("weight")?, Some(7));
            assert_eq!(
                (cx.src_id(), cx.dest_id(), cx.edge_id()),
                (GraphId(0), GraphId(1), GraphId(0))
            );
            Ok(Transition::Complete(()))
        },
        SearchOptions::new([GraphId(0)]),
    )?;
    assert_eq!(result.paths[0].nodes, [GraphId(0), GraphId(1)]);
    let index = graph.reach_index(ReachSpec {
        sets: vec![(1, vec![GraphId(1), GraphId(2)])],
        ..Default::default()
    })?;
    assert!(index.reaches(&graph, 1, GraphId(0))?);
    assert!(index.reaches(&graph, 1, GraphId(99)).is_err());
    Ok(())
}

#[test]
fn edge_ids_resolve_to_payload_rows() -> Result<(), rxgraph::GraphError> {
    let nodes = record_batch!(("id", UInt64, [0, 1])).unwrap();
    let edges = record_batch!(
        ("id", UInt64, [0]),
        ("src", UInt64, [0]),
        ("dest", UInt64, [1]),
        ("cost", UInt64, [5])
    )
    .unwrap();
    let graph = Graph::from_arrow(nodes, edges)?;
    assert_eq!(graph.edge_at(GraphId(0))?.u64("cost")?, Some(5));
    assert!(graph.edge_at(GraphId(1)).is_err());
    Ok(())
}

#[test]
fn rejects_sparse_ids_and_missing_endpoints() {
    let nodes = record_batch!(("id", UInt64, [0, 2])).unwrap();
    let edges = record_batch!(
        ("id", UInt64, [0]),
        ("src", UInt64, [0]),
        ("dest", UInt64, [1])
    )
    .unwrap();
    assert!(Graph::from_arrow(nodes, edges).is_err());
    let nodes = record_batch!(("id", UInt64, [0, 1])).unwrap();
    let edges = record_batch!(
        ("id", UInt64, [7]),
        ("src", UInt64, [0]),
        ("dest", UInt64, [1])
    )
    .unwrap();
    assert!(Graph::from_arrow(nodes, edges).is_err());
    assert!(Graph::from_parts([(), ()], [(0_usize, 2_usize)]).is_err());
}

#[test]
fn csr_fallback_preserves_edge_ids_and_order() -> Result<(), rxgraph::GraphError> {
    let edges: Vec<_> = (0..128_usize)
        .map(|i| {
            let source = if i < 90 { i / 6 } else { (i * 7) % 16 };
            (source, (i * 11 + 1) % 16)
        })
        .collect();
    let graph = Graph::from_parts(std::iter::repeat_n((), 16), edges.iter().copied())?;
    let actual = graph
        .edges()
        .map(|edge| {
            let edge = edge?;
            Ok((edge.id, edge.source, edge.destination))
        })
        .collect::<Result<Vec<_>, rxgraph::GraphError>>()?;
    let expected: Vec<_> = (0..16)
        .flat_map(|source| {
            edges
                .iter()
                .enumerate()
                .filter(move |(_, edge)| edge.0 == source)
        })
        .map(|(id, &(src, dest))| (GraphId(id), GraphId(src), GraphId(dest)))
        .collect();
    assert_eq!(actual, expected);
    Ok(())
}
