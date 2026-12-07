use rxgraph::{Graph, GraphId};

#[test]
fn dot_preserves_topology_and_ids() {
    let graph = Graph::from_parts([(), (), ()], [(0_usize, 1_usize), (0, 1), (1, 1)]).unwrap();
    let dot = format!("{}", graph.dot());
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
    assert_eq!(format!("{:?}", graph.dot()), dot);
    assert_eq!(
        format!("{graph:?}"),
        "Graph { node_count: 3, edge_count: 3 }"
    );
}

#[test]
fn dot_works_for_native_typed_graphs() {
    let graph = Graph::from_parts(["payload"], [(0_usize, 0_usize, ())]).unwrap();
    assert_eq!(
        format!("{}", graph.dot()),
        "digraph {\n    n0 [label=\"0\"];\n    n0 -> n0 [label=\"0\"];\n}\n"
    );
}

#[test]
fn nodes_and_edges_can_be_formatted() {
    let graph = Graph::from_parts(["alpha", "beta"], [(0_usize, 1_usize, 3)]).unwrap();
    let node = graph.nodes().next().unwrap().unwrap();
    let edge = graph.edges().next().unwrap().unwrap();
    assert_eq!(node.id, GraphId(0));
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
    let node = graph.nodes().next().unwrap().unwrap();
    let edge = graph.edges().next().unwrap().unwrap();
    assert_eq!(format!("{node}"), r#"Node(id=0, payload={"name": "a"})"#);
    assert_eq!(
        format!("{edge}"),
        r#"Edge(id=0, source=0, destination=1, payload={"cost": "5"})"#
    );
    assert!(format!("{node:?}").contains("name"));
    assert!(format!("{edge:?}").contains("cost"));
}
