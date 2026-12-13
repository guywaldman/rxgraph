use rxgraph::{Graph, NodeId};

#[cfg(feature = "display")]
#[test]
fn dot_preserves_topology_and_ids() {
    let graph = Graph::from_parts([(), (), ()], [(0_usize, 1_usize), (0, 1), (1, 1)]).unwrap();
    let dot = format!("{}", graph.dot().unwrap());
    assert_eq!(
        dot,
        concat!(
            "digraph {\n",
            "    n0 [label=\"0\"];\n",
            "    n1 [label=\"1\"];\n",
            "    n2 [label=\"2\"];\n",
            "    n0 -> n1 [label=\"0\"];\n",
            "    n0 -> n1 [label=\"1\"];\n",
            "    n1 -> n1 [label=\"2\"];\n",
            "}\n"
        )
    );
    assert_eq!(format!("{:?}", graph.dot().unwrap()), dot);
    assert_eq!(
        format!("{graph:?}"),
        "Graph { node_count: 3, edge_count: 3 }"
    );
}

#[cfg(feature = "display")]
#[test]
fn dot_works_for_native_typed_graphs() {
    let graph = Graph::from_parts(["payload"], [(0_usize, 0_usize, ())]).unwrap();
    assert_eq!(
        format!("{}", graph.dot().unwrap()),
        "digraph {\n    n0 [label=\"0: \\\"payload\\\"\"];\n    n0 -> n0 [label=\"0: ()\"];\n}\n"
    );
}

#[test]
fn nodes_and_edges_can_be_formatted() {
    let graph = Graph::from_parts(["alpha", "beta"], [(0_usize, 1_usize, 3)]).unwrap();
    let node = graph.nodes().next().unwrap();
    let edge = graph.edges().next().unwrap();
    assert_eq!(node.id, NodeId(0));
    assert_eq!(format!("{node}"), r#"Node(id=0, payload="alpha")"#);
    assert_eq!(
        format!("{edge}"),
        r#"Edge(id=0, source=0, destination=1, payload=3)"#
    );
    assert!(format!("{node:?}").contains("alpha"));
    assert!(format!("{edge:?}").contains("payload: 3"));
}

#[test]
fn arrow_nodes_and_edges_can_be_formatted() {
    use arrow::array::record_batch;
    let graph = Graph::from_arrow(
        record_batch!(("id", UInt64, [0, 1]), ("name", Utf8, ["a", "b"])).unwrap(),
        record_batch!(
            ("id", UInt64, [0]),
            ("src", UInt64, [0]),
            ("dest", UInt64, [1]),
            ("cost", UInt64, [5])
        )
        .unwrap(),
    )
    .unwrap();
    let node = graph.nodes().next().unwrap();
    let edge = graph.edges().next().unwrap();
    assert_eq!(format!("{node}"), r#"Node(id=0, payload={"name": "a"})"#);
    assert_eq!(
        format!("{edge}"),
        r#"Edge(id=0, source=0, destination=1, payload={"cost": "5"})"#
    );
    assert!(format!("{node:?}").contains("name"));
    assert!(format!("{edge:?}").contains("cost"));
}

#[cfg(feature = "display")]
#[test]
fn dot_includes_arrow_payloads() {
    use arrow::array::record_batch;
    let graph = Graph::from_arrow(
        record_batch!(("id", UInt64, [0, 1]), ("name", Utf8, ["Home", "Airport"])).unwrap(),
        record_batch!(
            ("id", UInt64, [0]),
            ("src", UInt64, [0]),
            ("dest", UInt64, [1]),
            ("fare", UInt64, [12])
        )
        .unwrap(),
    )
    .unwrap();
    let dot = graph.dot().unwrap().to_string();
    assert!(dot.contains(r#"n0 [label="0: {\"name\": \"Home\"}"]"#));
    assert!(dot.contains(r#"n0 -> n1 [label="0: {\"fare\": \"12\"}"]"#));
}

#[cfg(feature = "display")]
#[test]
fn dot_returns_store_errors() {
    use rxgraph::{EdgeId, GraphError, native::GraphStore};

    struct FailingStore(bool);
    impl GraphStore for FailingStore {
        type Node = u8;
        type Edge = u8;
        fn node(&self, _: NodeId) -> Result<&u8, GraphError> {
            if self.0 {
                Err(GraphError::message("node failed"))
            } else {
                Ok(&1)
            }
        }
        fn edge(&self, _: EdgeId) -> Result<&u8, GraphError> {
            Err(GraphError::message("edge failed"))
        }
    }
    let graph = Graph::from_parts([(), ()], [(0_usize, 1_usize)]).unwrap();
    let node_store = graph.with_store(FailingStore(true)).unwrap();
    assert_eq!(
        node_store
            .try_nodes()
            .next()
            .unwrap()
            .unwrap_err()
            .to_string(),
        "node failed"
    );
    assert_eq!(node_store.dot().unwrap_err().to_string(), "node failed");
    let edge_store = graph.with_store(FailingStore(false)).unwrap();
    assert_eq!(
        edge_store
            .try_edges()
            .next()
            .unwrap()
            .unwrap_err()
            .to_string(),
        "edge failed"
    );
    assert_eq!(edge_store.dot().unwrap_err().to_string(), "edge failed");
}

#[cfg(feature = "display")]
#[test]
fn dot_escapes_payload_quotes_and_backslashes() {
    let graph = Graph::from_parts(["a\"b\\c\nd"], [] as [(usize, usize, u8); 0]).unwrap();
    let dot = graph.dot().unwrap().to_string();
    assert!(dot.contains(r#"n0 [label="0: \"a\\\"b\\\\c\\nd\""]"#));
}
