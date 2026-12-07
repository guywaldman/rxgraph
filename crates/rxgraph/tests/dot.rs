use rxgraph::Graph;

#[test]
fn dot_preserves_topology_and_escapes_ids() {
    let graph = Graph::from_topology(
        ["a\"\\\n", "b", "isolated"],
        [
            ("one", "a\"\\\n", "b"),
            ("two", "a\"\\\n", "b"),
            ("loop", "b", "b"),
        ],
    )
    .unwrap();
    let dot = format!("{}", graph.dot());
    assert_eq!(
        dot,
        concat!(
            "digraph {\n",
            "    n0 [label=\"a\\\"\\\\\\n\"];\n",
            "    n1 [label=\"b\"];\n",
            "    n2 [label=\"isolated\"];\n",
            "    n0 -> n1 [label=\"one\"];\n",
            "    n0 -> n1 [label=\"two\"];\n",
            "    n1 -> n1 [label=\"loop\"];\n",
            "}\n",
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
    let graph = Graph::from_parts([(42_u64, "payload")], [(5_u64, 42_u64, 42_u64, ())]).unwrap();
    assert_eq!(
        format!("{}", graph.dot()),
        "digraph {\n    n0 [label=\"42\"];\n    n0 -> n0 [label=\"5\"];\n}\n"
    );
}

#[test]
fn nodes_and_edges_can_be_formatted() {
    let graph = Graph::from_parts([("a", "alpha"), ("b", "beta")], [("ab", "a", "b", 3)]).unwrap();
    let node = graph.nodes().next().unwrap().unwrap();
    let edge = graph.edges().next().unwrap().unwrap();
    assert_eq!(format!("{node}"), r#"Node(id="a", payload="alpha")"#);
    assert_eq!(
        format!("{edge}"),
        r#"Edge(id="ab", source="a", destination="b", payload=3)"#
    );
    assert!(format!("{node:?}").contains("alpha"));
    assert!(format!("{edge:?}").contains("payload: 3"));
}

#[test]
fn arrow_nodes_and_edges_can_be_formatted() {
    use arrow::array::record_batch;
    let graph = Graph::from_arrow(
        record_batch!(("id", UInt64, [1, 2]), ("name", Utf8, ["a", "b"])).unwrap(),
        record_batch!(
            ("id", UInt64, [3]),
            ("src", UInt64, [1]),
            ("dest", UInt64, [2]),
            ("cost", UInt64, [5])
        )
        .unwrap(),
    )
    .unwrap();
    let node = graph.nodes().next().unwrap().unwrap();
    let edge = graph.edges().next().unwrap().unwrap();
    assert_eq!(format!("{node}"), r#"Node(id=1, payload={"name": "a"})"#);
    assert_eq!(
        format!("{edge}"),
        r#"Edge(id=3, source=1, destination=2, payload={"cost": "5"})"#
    );
    assert!(format!("{node:?}").contains("name"));
    assert!(format!("{edge:?}").contains("cost"));
}
