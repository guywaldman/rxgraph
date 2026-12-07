use arrow::array::record_batch;
use rxgraph::{Graph, GraphId};

#[test]
fn topology_ids_are_rows_and_validate_endpoints() -> Result<(), rxgraph::GraphError> {
    let graph = Graph::from_parts(
        [(), (), (), ()],
        [
            (GraphId(2), GraphId(3)),
            (GraphId(0), GraphId(1)),
            (GraphId(0), GraphId(1)),
            (GraphId(1), GraphId(1)),
        ],
    )?;
    assert_eq!(graph.bfs(GraphId(0), None)?, [GraphId(0), GraphId(1)]);
    assert_eq!(
        graph.shortest_path(GraphId(2), GraphId(3))?,
        Some(vec![GraphId(2), GraphId(3)])
    );
    let edges = graph.edges().collect::<Result<Vec<_>, _>>()?;
    assert_eq!(
        edges
            .iter()
            .map(|e| (e.id, e.source, e.destination))
            .collect::<Vec<_>>(),
        [
            (GraphId(1), GraphId(0), GraphId(1)),
            (GraphId(2), GraphId(0), GraphId(1)),
            (GraphId(3), GraphId(1), GraphId(1)),
            (GraphId(0), GraphId(2), GraphId(3))
        ]
    );
    assert!(Graph::from_parts([()], [(GraphId(0), GraphId(1))]).is_err());
    assert!(graph.bfs(GraphId(usize::MAX), None).is_err());
    Ok(())
}

#[test]
fn mutation_reindexes_and_invalid_extend_is_atomic() -> Result<(), rxgraph::GraphError> {
    let mut graph = Graph::from_parts(
        ["a", "b", "c"],
        [
            (GraphId(0), GraphId(1), 10),
            (GraphId(1), GraphId(2), 20),
            (GraphId(0), GraphId(2), 30),
        ],
    )?;
    assert!(graph.extend(["d"], [(GraphId(3), GraphId(7), 40)]).is_err());
    assert_eq!((graph.node_count(), graph.edge_count()), (3, 3));
    assert_eq!(graph.remove_node(GraphId(1))?, Some("b"));
    assert_eq!((graph.node_count(), graph.edge_count()), (2, 1));
    assert_eq!(graph.node_at(GraphId(1))?, &"c");
    assert_eq!(graph.edge_at(GraphId(0))?, &30);
    assert_eq!(graph.bfs(GraphId(0), None)?, [GraphId(0), GraphId(1)]);
    assert_eq!(graph.add_node("d"), GraphId(2));
    assert_eq!(graph.add_edge(GraphId(1), GraphId(2), 40)?, GraphId(1));
    assert_eq!(graph.remove_edge(GraphId(0))?, Some(30));
    assert_eq!(graph.edge_at(GraphId(0))?, &40);
    assert_eq!(graph.remove_edge(GraphId(50))?, None);
    assert_eq!(graph.replace_node(GraphId(1), "updated"), Some("c"));
    assert_eq!(graph.node_at(GraphId(1))?, &"updated");
    assert_eq!(graph.replace_node(GraphId(50), "missing"), None);
    assert!(
        graph
            .replace_edge(GraphId(0), GraphId(0), GraphId(50), 99)
            .is_err()
    );
    assert_eq!(graph.edge_at(GraphId(0))?, &40);
    assert_eq!(
        graph.replace_edge(GraphId(0), GraphId(0), GraphId(2), 99)?,
        Some(40)
    );
    assert_eq!(graph.bfs(GraphId(0), None)?, [GraphId(0), GraphId(2)]);
    assert_eq!(
        graph.replace_edge(GraphId(50), GraphId(0), GraphId(1), 99)?,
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
        [(GraphId(0), GraphId(1), 10), (GraphId(1), GraphId(2), 20)],
    )?;
    let result = graph.search_with(
        0,
        |cx| {
            let cost = cx.state() + cx.edge()?;
            assert_eq!(cx.edge_id().0 + 1, cx.dest_id().0);
            Ok::<_, rxgraph::GraphError>(if cx.dest_id() == GraphId(2) {
                Transition::Complete(cost)
            } else {
                Transition::Continue(cost)
            })
        },
        SearchOptions {
            parallel: false,
            ..SearchOptions::new([GraphId(0)])
        },
    )?;
    assert_eq!(result.paths.len(), 1);
    let path = &result.paths[0];
    assert_eq!(
        path.nodes.iter().map(|node| node.id).collect::<Vec<_>>(),
        [GraphId(0), GraphId(1), GraphId(2)]
    );
    assert_eq!(
        path.edges.iter().map(|edge| edge.id).collect::<Vec<_>>(),
        [GraphId(0), GraphId(1)]
    );
    assert_eq!(path.state, 30);
    Ok(())
}

#[test]
fn reachability_uses_local_ids() -> Result<(), rxgraph::GraphError> {
    use rxgraph::ReachSpec;
    let graph = Graph::from_parts(
        [(), (), ()],
        [(GraphId(0), GraphId(1)), (GraphId(1), GraphId(2))],
    )?;
    let index = graph.reach_index(ReachSpec {
        sets: vec![(9, vec![GraphId(2)])],
        skip_edge: Some(&|edge| edge == GraphId(0)),
    })?;
    assert_eq!(index.targets(&graph, 9)?, &[GraphId(2)]);
    assert!(!index.reaches(&graph, 9, GraphId(0))?);
    assert!(index.reaches(&graph, 9, GraphId(1))?);
    let other = Graph::from_parts([(), (), ()], [(GraphId(0), GraphId(1))])?;
    assert!(index.reaches(&other, 9, GraphId(1)).is_err());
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
        fn outgoing(&self, id: GraphId) -> Result<&[OutgoingEdge], GraphError> {
            self.outgoing
                .get(id.0)
                .map(Vec::as_slice)
                .ok_or_else(|| GraphError::message("unknown source"))
        }
        fn outgoing_columns(&self, id: GraphId) -> Option<(&[GraphId], &[GraphId])> {
            self.columns_used.set(true);
            if id == GraphId(0) {
                Some((
                    &[GraphId(0)],
                    if self.invalid_columns {
                        &[]
                    } else {
                        &[GraphId(1)]
                    },
                ))
            } else {
                Some((&[], &[]))
            }
        }
        fn node(&self, id: GraphId) -> Result<&u8, GraphError> {
            self.nodes
                .get(id.0)
                .ok_or_else(|| GraphError::message("unknown node"))
        }
        fn edge(&self, id: GraphId) -> Result<&u8, GraphError> {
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
            assert_eq!(cx.id(), GraphId(0));
            Ok(*cx.node()?)
        }
        fn transition(
            &self,
            cx: &EdgeCtx<'_, '_, u8, u8, u8>,
        ) -> Result<Transition<u8>, GraphError> {
            assert_eq!(
                (cx.src_id(), cx.dest_id(), cx.edge_id()),
                (GraphId(0), GraphId(1), GraphId(0))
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
                edge: GraphId(0),
                dest: GraphId(1),
            }],
            vec![],
        ],
    };
    let result = native::search(&store, K, SearchOptions::new([GraphId(0)]))?;
    assert!(store.columns_used.get());
    assert_eq!(result.paths[0].state, 9);
    assert_eq!(result.paths[0].nodes[1].id, GraphId(1));
    assert!(native::search(&store, K, SearchOptions::new([GraphId(2)])).is_err());
    let invalid = Store {
        invalid_columns: true,
        ..store
    };
    assert!(native::search(&invalid, K, SearchOptions::new([GraphId(0)])).is_err());
    Ok(())
}
