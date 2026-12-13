use rxgraph::{ColumnarGraph, EdgeId, Graph, GraphError, NodeId, native::GraphStore};

#[test]
fn typed_neighbors_include_payloads_and_preserve_edge_identity() -> Result<(), GraphError> {
    let mut graph: Graph<&str, u32> = Graph::from_parts(
        ["a", "b", "c", "isolated"],
        [(2_usize, 1_usize, 30), (0, 1, 10), (0, 1, 11), (1, 1, 40)],
    )?;
    let rows = |neighbors: Vec<rxgraph::Neighbor<&&str, &u32>>| {
        neighbors
            .into_iter()
            .map(|n| {
                (
                    n.node.id,
                    n.node.payload.to_string(),
                    n.edge.id,
                    n.edge.source,
                    n.edge.destination,
                    *n.edge.payload,
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        rows(graph.outgoing(0_usize)?.collect()),
        [
            (
                NodeId(1),
                "b".to_string(),
                EdgeId(1),
                NodeId(0),
                NodeId(1),
                10
            ),
            (
                NodeId(1),
                "b".to_string(),
                EdgeId(2),
                NodeId(0),
                NodeId(1),
                11
            ),
        ]
    );
    assert_eq!(
        rows(graph.incoming(1_usize)?.collect()),
        [
            (
                NodeId(0),
                "a".to_string(),
                EdgeId(1),
                NodeId(0),
                NodeId(1),
                10
            ),
            (
                NodeId(0),
                "a".to_string(),
                EdgeId(2),
                NodeId(0),
                NodeId(1),
                11
            ),
            (
                NodeId(1),
                "b".to_string(),
                EdgeId(3),
                NodeId(1),
                NodeId(1),
                40
            ),
            (
                NodeId(2),
                "c".to_string(),
                EdgeId(0),
                NodeId(2),
                NodeId(1),
                30
            ),
        ]
    );
    assert_eq!(graph.outgoing(3_usize)?.count(), 0);
    assert_eq!(graph.incoming(3_usize)?.count(), 0);
    assert!(graph.outgoing(99_usize).is_err());
    assert!(graph.incoming(99_usize).is_err());
    assert_eq!(GraphStore::outgoing(&graph, NodeId(0))?.len(), 2);

    graph.add_edge(NodeId(2), NodeId(1), 50)?;
    assert_eq!(
        graph
            .incoming(1_usize)?
            .map(|n| *n.edge.payload)
            .collect::<Vec<_>>(),
        [10, 11, 40, 30, 50]
    );
    assert_eq!(graph.remove_edge(EdgeId(2)), Some(11));
    assert_eq!(
        graph
            .incoming(1_usize)?
            .map(|n| *n.edge.payload)
            .collect::<Vec<_>>(),
        [10, 40, 30, 50]
    );
    assert_eq!(graph.remove_node(NodeId(2)), Some("c"));
    assert_eq!(
        graph
            .incoming(1_usize)?
            .map(|n| *n.edge.payload)
            .collect::<Vec<_>>(),
        [10, 40]
    );
    Ok(())
}

#[test]
fn arrow_neighbors_expose_rows() -> Result<(), GraphError> {
    use arrow::array::record_batch;
    let graph = ColumnarGraph::from_arrow(
        record_batch![("id", UInt64, [0, 1, 2]), ("name", Utf8, ["a", "b", "c"])].unwrap(),
        record_batch![
            ("id", UInt64, [0, 1]),
            ("src", UInt64, [0, 2]),
            ("dest", UInt64, [1, 1]),
            ("cost", UInt64, [3, 7])
        ]
        .unwrap(),
    )?;
    let rows = graph
        .incoming(1_usize)?
        .map(|n| {
            Ok((
                n.node.id,
                n.node.payload.string("name")?,
                n.edge.id,
                n.edge.payload.u64("cost")?,
            ))
        })
        .collect::<Result<Vec<_>, GraphError>>()?;
    assert_eq!(
        rows,
        [
            (NodeId(0), Some("a".into()), EdgeId(0), Some(3)),
            (NodeId(2), Some("c".into()), EdgeId(1), Some(7))
        ]
    );
    let next = graph.outgoing(0_usize)?.next().unwrap();
    assert_eq!(next.node.id, NodeId(1));
    assert_eq!(next.node.payload.string("name")?, Some("b".into()));
    assert_eq!(next.edge.payload.u64("cost")?, Some(3));
    assert!(graph.outgoing(9_usize).is_err());
    assert!(graph.incoming(9_usize).is_err());
    Ok(())
}

#[test]
fn custom_store_adjacency_loads_payloads_lazily_and_reports_errors() -> Result<(), GraphError> {
    struct Store;
    impl GraphStore for Store {
        type Node = u32;
        type Edge = u32;
        fn node(&self, id: NodeId) -> Result<&u32, GraphError> {
            if id == NodeId(2) {
                Err(GraphError::message("node failed"))
            } else {
                Ok(&42)
            }
        }
        fn edge(&self, id: EdgeId) -> Result<&u32, GraphError> {
            if id == EdgeId(1) {
                Err(GraphError::message("edge failed"))
            } else {
                Ok(&7)
            }
        }
    }
    let topology = ColumnarGraph::from_parts([(), (), ()], [(0_usize, 1_usize), (0, 2)])?;
    let graph = topology.with_store(Store)?;
    let mut outgoing = graph.try_outgoing(0_usize)?;
    let first = outgoing.next().unwrap()?;
    assert_eq!((*first.node.payload, *first.edge.payload), (42, 7));
    assert_eq!(
        outgoing.next().unwrap().unwrap_err().to_string(),
        "node failed"
    );
    assert_eq!(
        graph
            .try_incoming(2_usize)?
            .next()
            .unwrap()
            .unwrap_err()
            .to_string(),
        "edge failed"
    );
    assert!(graph.try_outgoing(99_usize).is_err());
    assert!(graph.try_incoming(99_usize).is_err());
    Ok(())
}
