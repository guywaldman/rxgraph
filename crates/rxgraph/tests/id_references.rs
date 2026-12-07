use arrow::array::record_batch;
use rxgraph::{EdgeIndex, Graph, GraphId, NodeIndex, ReachSpec, SearchOptions, Transition};

#[test]
fn ids_and_indexes_resolve_without_numeric_ambiguity() -> Result<(), rxgraph::GraphError> {
    let nodes = record_batch!(
        ("id", UInt64, [10, 0, 20]),
        ("value", UInt64, [100, 200, 300])
    )
    .unwrap();
    let edges = record_batch!(
        ("id", UInt64, [42, 0]),
        ("src", UInt64, [10, 0]),
        ("dest", UInt64, [0, 20]),
        ("weight", UInt64, [7, 9])
    )
    .unwrap();
    let graph = Graph::from_arrow(nodes, edges)?;
    assert_eq!(graph.bfs(10_u64, None)?, graph.bfs(NodeIndex(0), None)?);
    assert_eq!(graph.bfs(0_u64, None)?, [GraphId::U64(0), GraphId::U64(20)]);
    assert_eq!(graph.dfs(NodeIndex(0), None)?, graph.dfs(10_u64, None)?);
    assert_eq!(
        graph.shortest_path(NodeIndex(0), 20_u64)?,
        graph.shortest_path(10_u64, NodeIndex(2))?
    );
    assert_eq!(
        graph.ancestors_many(&[NodeIndex(2)])?,
        graph.ancestors_many(&[20_u64])?
    );
    assert_eq!(
        graph.descendants_many(&[NodeIndex(0)])?,
        graph.descendants_many(&[10_u64])?
    );
    assert_eq!(graph.node_id_at(0_u64), Some(GraphId::U64(0)));
    assert_eq!(graph.node_id_at(NodeIndex(0)), Some(GraphId::U64(10)));
    assert_eq!(graph.node_at(0_u64)?.u64("value")?, Some(200));
    assert_eq!(graph.node_at(NodeIndex(0))?.u64("value")?, Some(100));
    assert_eq!(graph.edge_at(0_u64)?.u64("weight")?, Some(9));
    assert_eq!(graph.edge_at(EdgeIndex(0))?.u64("weight")?, Some(7));
    assert!(graph.node_at(NodeIndex(3)).is_err());
    assert!(graph.node_at(99_u64).is_err());
    assert!(graph.edge_at(EdgeIndex(2)).is_err());
    assert!(graph.edge_at(99_u64).is_err());

    let search = |options| {
        graph.search_with(
            (),
            |cx| {
                assert_eq!(cx.src()?.u64("value")?, Some(100));
                assert_eq!(cx.dest()?.u64("value")?, Some(200));
                assert_eq!(cx.edge()?.u64("weight")?, Some(7));
                assert_eq!(
                    (cx.src_index(), cx.dest_index(), cx.edge_index()),
                    (NodeIndex(0), NodeIndex(1), EdgeIndex(0))
                );
                Ok(Transition::Complete(()))
            },
            options,
        )
    };
    let by_id = search(SearchOptions::new([10_u64]))?;
    let by_index = search(SearchOptions::new([NodeIndex(0)]))?;
    assert_eq!(by_id.paths[0].nodes, by_index.paths[0].nodes);

    let index = graph.reach_index(ReachSpec {
        sets: vec![(1, vec![20_u64.into(), NodeIndex(1).into()])],
        ..Default::default()
    })?;
    assert!(index.reaches(&graph, 1, 10_u64)?);
    assert!(index.reaches(&graph, 1, NodeIndex(0))?);
    assert!(index.reaches(&graph, 1, 99_u64).is_err());
    Ok(())
}

#[test]
fn string_edge_ids_resolve_to_the_correct_payload() -> Result<(), rxgraph::GraphError> {
    let nodes = record_batch!(("id", Utf8, ["a", "b"])).unwrap();
    let edges = record_batch!(
        ("id", Utf8, ["route"]),
        ("src", Utf8, ["a"]),
        ("dest", Utf8, ["b"]),
        ("cost", UInt64, [5])
    )
    .unwrap();
    let graph = Graph::from_arrow(nodes, edges)?;
    assert_eq!(graph.edge_at("route")?.u64("cost")?, Some(5));
    assert_eq!(graph.edge_at(EdgeIndex(0))?.u64("cost")?, Some(5));
    assert!(graph.edge_at("missing").is_err());
    Ok(())
}
