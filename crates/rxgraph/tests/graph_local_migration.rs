use arrow::array::record_batch;
use rxgraph::{Graph, NodeId};

#[test]
fn topology_ids_are_rows_and_validate_endpoints() -> Result<(), rxgraph::GraphError> {
    let graph = Graph::from_parts(
        [(), (), (), ()],
        [
            (NodeId(2), NodeId(3)),
            (NodeId(0), NodeId(1)),
            (NodeId(0), NodeId(1)),
            (NodeId(1), NodeId(1)),
        ],
    )?;
    assert_eq!(graph.bfs(NodeId(0), None)?, [NodeId(0), NodeId(1)]);
    assert_eq!(
        graph.shortest_path(NodeId(2), NodeId(3))?,
        Some(vec![NodeId(2), NodeId(3)])
    );
    let edges = graph.edges().collect::<Result<Vec<_>, _>>()?;
    assert_eq!(
        edges
            .iter()
            .map(|e| (e.id, e.source, e.destination))
            .collect::<Vec<_>>(),
        [
            (NodeId(1), NodeId(0), NodeId(1)),
            (NodeId(2), NodeId(0), NodeId(1)),
            (NodeId(3), NodeId(1), NodeId(1)),
            (NodeId(0), NodeId(2), NodeId(3))
        ]
    );
    assert!(Graph::from_parts([()], [(NodeId(0), NodeId(1))]).is_err());
    assert!(graph.bfs(NodeId(usize::MAX), None).is_err());
    Ok(())
}

#[test]
fn mutation_reindexes_and_invalid_extend_is_atomic() -> Result<(), rxgraph::GraphError> {
    let mut graph = Graph::from_parts(
        ["a", "b", "c"],
        [
            (NodeId(0), NodeId(1), 10),
            (NodeId(1), NodeId(2), 20),
            (NodeId(0), NodeId(2), 30),
        ],
    )?;
    assert!(graph.extend(["d"], [(NodeId(3), NodeId(7), 40)]).is_err());
    assert_eq!((graph.node_count(), graph.edge_count()), (3, 3));
    assert_eq!(graph.remove_node(NodeId(1))?, Some("b"));
    assert_eq!((graph.node_count(), graph.edge_count()), (2, 1));
    assert_eq!(graph.node_at(NodeId(1))?, &"c");
    assert_eq!(graph.edge_at(NodeId(0))?, &30);
    assert_eq!(graph.bfs(NodeId(0), None)?, [NodeId(0), NodeId(1)]);
    assert_eq!(graph.add_node("d"), NodeId(2));
    assert_eq!(graph.add_edge(NodeId(1), NodeId(2), 40)?, NodeId(1));
    assert_eq!(graph.remove_edge(NodeId(0))?, Some(30));
    assert_eq!(graph.edge_at(NodeId(0))?, &40);
    assert_eq!(graph.remove_edge(NodeId(50))?, None);
    assert_eq!(graph.replace_node(NodeId(1), "updated"), Some("c"));
    assert_eq!(graph.node_at(NodeId(1))?, &"updated");
    assert_eq!(graph.replace_node(NodeId(50), "missing"), None);
    assert!(
        graph
            .replace_edge(NodeId(0), NodeId(0), NodeId(50), 99)
            .is_err()
    );
    assert_eq!(graph.edge_at(NodeId(0))?, &40);
    assert_eq!(
        graph.replace_edge(NodeId(0), NodeId(0), NodeId(2), 99)?,
        Some(40)
    );
    assert_eq!(graph.bfs(NodeId(0), None)?, [NodeId(0), NodeId(2)]);
    assert_eq!(
        graph.replace_edge(NodeId(50), NodeId(0), NodeId(1), 99)?,
        None
    );
    Ok(())
}

#[test]
fn arrow_identity_columns_must_match_rows() {
    let nodes = record_batch!(("id", UInt64, [0, 1])).unwrap();
    let valid = record_batch!(
        ("id", UInt64, [0]),
        ("src", UInt64, [0]),
        ("dest", UInt64, [1])
    )
    .unwrap();
    assert!(Graph::from_arrow(nodes.clone(), valid).is_ok());
    let sparse = record_batch!(
        ("id", UInt64, [9]),
        ("src", UInt64, [0]),
        ("dest", UInt64, [1])
    )
    .unwrap();
    assert!(Graph::from_arrow(nodes.clone(), sparse).is_err());
    let missing = record_batch!(
        ("id", UInt64, [0]),
        ("src", UInt64, [0]),
        ("dest", UInt64, [2])
    )
    .unwrap();
    assert!(Graph::from_arrow(nodes, missing).is_err());
    let labels = record_batch!(("id", Utf8, ["a", "b"])).unwrap();
    let edges = record_batch!(
        ("id", Utf8, ["e"]),
        ("src", Utf8, ["a"]),
        ("dest", Utf8, ["b"])
    )
    .unwrap();
    assert!(Graph::from_arrow(labels, edges).is_err());
}

#[test]
fn native_kernel_receives_and_returns_local_ids() -> Result<(), Box<dyn std::error::Error>> {
    use rxgraph::{SearchOptions, Transition};
    let graph = Graph::from_parts(
        ["a", "b", "c"],
        [(NodeId(0), NodeId(1), 10), (NodeId(1), NodeId(2), 20)],
    )?;
    let result = graph.search_with(
        0,
        |cx| {
            let cost = cx.state() + cx.edge()?;
            assert_eq!(cx.edge_id().0 + 1, cx.dest_id().0);
            Ok::<_, rxgraph::GraphError>(if cx.dest_id() == NodeId(2) {
                Transition::Complete(cost)
            } else {
                Transition::Continue(cost)
            })
        },
        SearchOptions {
            parallel: false,
            ..SearchOptions::new([NodeId(0)])
        },
    )?;
    assert_eq!(result.paths.len(), 1);
    let path = &result.paths[0];
    assert_eq!(
        path.nodes.iter().map(|node| node.id).collect::<Vec<_>>(),
        [NodeId(0), NodeId(1), NodeId(2)]
    );
    assert_eq!(
        path.edges.iter().map(|edge| edge.id).collect::<Vec<_>>(),
        [NodeId(0), NodeId(1)]
    );
    assert_eq!(path.state, 30);
    Ok(())
}

#[test]
fn reachability_uses_local_ids() -> Result<(), rxgraph::GraphError> {
    use rxgraph::ReachSpec;
    let graph = Graph::from_parts(
        [(), (), ()],
        [(NodeId(0), NodeId(1)), (NodeId(1), NodeId(2))],
    )?;
    let index = graph.reach_index(ReachSpec {
        sets: vec![(9, vec![NodeId(2)])],
        skip_edge: Some(&|edge| edge == NodeId(0)),
    })?;
    assert_eq!(index.targets(&graph, 9)?, &[NodeId(2)]);
    assert!(!index.reaches(&graph, 9, NodeId(0))?);
    assert!(index.reaches(&graph, 9, NodeId(1))?);
    let other = Graph::from_parts([(), (), ()], [(NodeId(0), NodeId(1))])?;
    assert!(index.reaches(&other, 9, NodeId(1)).is_err());
    Ok(())
}

#[test]
fn standalone_store_uses_local_ids() -> Result<(), Box<dyn std::error::Error>> {
    use rxgraph::{
        GraphError, SearchOptions, Transition,
        native::{self, EdgeCtx, GraphStore, OutgoingEdge, StartCtx},
    };
    struct Store {
        nodes: [u8; 2],
        edges: [u8; 1],
        outgoing: [Vec<OutgoingEdge>; 2],
        columns_used: std::cell::Cell<bool>,
        invalid_columns: bool,
    }
    impl GraphStore for Store {
        type Node = u8;
        type Edge = u8;
        fn dense_node_count(&self) -> Option<usize> {
            Some(self.nodes.len())
        }
        fn outgoing(&self, id: NodeId) -> Result<&[OutgoingEdge], GraphError> {
            self.outgoing
                .get(id.0)
                .map(Vec::as_slice)
                .ok_or_else(|| GraphError::message("unknown source"))
        }
        fn outgoing_columns(&self, id: NodeId) -> Option<(&[NodeId], &[NodeId])> {
            self.columns_used.set(true);
            if id == NodeId(0) {
                Some((
                    &[NodeId(0)],
                    if self.invalid_columns {
                        &[]
                    } else {
                        &[NodeId(1)]
                    },
                ))
            } else {
                Some((&[], &[]))
            }
        }
        fn node(&self, id: NodeId) -> Result<&u8, GraphError> {
            self.nodes
                .get(id.0)
                .ok_or_else(|| GraphError::message("unknown node"))
        }
        fn edge(&self, id: NodeId) -> Result<&u8, GraphError> {
            self.edges
                .get(id.0)
                .ok_or_else(|| GraphError::message("unknown edge"))
        }
    }
    struct K;
    impl native::Kernel for K {
        type Node = u8;
        type Edge = u8;
        type State = u8;
        type Error = GraphError;
        fn initial_state(&self, cx: &StartCtx<'_, u8, u8>) -> Result<u8, GraphError> {
            assert_eq!(cx.id(), NodeId(0));
            Ok(*cx.node()?)
        }
        fn transition(
            &self,
            cx: &EdgeCtx<'_, '_, u8, u8, u8>,
        ) -> Result<Transition<u8>, GraphError> {
            assert_eq!(
                (cx.src_id(), cx.dest_id(), cx.edge_id()),
                (NodeId(0), NodeId(1), NodeId(0))
            );
            Ok(Transition::Complete(cx.state() + cx.edge()? + cx.dest()?))
        }
    }
    let store = Store {
        nodes: [2, 3],
        edges: [4],
        columns_used: std::cell::Cell::new(false),
        invalid_columns: false,
        outgoing: [
            vec![OutgoingEdge {
                edge: NodeId(0),
                dest: NodeId(1),
            }],
            vec![],
        ],
    };
    let result = native::search(&store, K, SearchOptions::new([NodeId(0)]))?;
    assert!(store.columns_used.get());
    assert_eq!(result.paths[0].state, 9);
    assert_eq!(result.paths[0].nodes[1].id, NodeId(1));
    assert!(native::search(&store, K, SearchOptions::new([NodeId(2)])).is_err());
    let invalid = Store {
        invalid_columns: true,
        ..store
    };
    assert!(native::search(&invalid, K, SearchOptions::new([NodeId(0)])).is_err());
    Ok(())
}
