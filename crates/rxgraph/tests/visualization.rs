#![cfg(feature = "display")]

use rxgraph::{ColumnarGraph, Graph, GraphError, NodeId};

#[test]
fn labels_can_use_ids_payloads_and_edge_endpoints_without_debug() -> Result<(), GraphError> {
    struct Person(&'static str);
    struct Cost(u32);
    let graph: Graph<Person, Cost> = Graph::from_parts(
        [Person("Ada"), Person("B\"ob")],
        [(0_usize, 1_usize, Cost(7)), (0, 1, Cost(8))],
    )?;
    let dot = graph
        .dot_with(
            |n| format!("{}: {}", n.id, n.payload.0),
            |e| format!("{} -> {}: {}", e.source, e.destination, e.payload.0),
        )?
        .to_string();
    assert!(dot.contains("n1 [label=\"1: B\\\"ob\"]"));
    assert!(dot.contains("n0 -> n1 [label=\"0 -> 1: 7\"]"));
    assert!(dot.contains("n0 -> n1 [label=\"0 -> 1: 8\"]"));
    let mermaid = graph
        .mermaid_with(
            |n| format!("{}#\"{}", n.id, n.payload.0),
            |e| format!("cost|{}", e.payload.0),
        )?
        .to_string();
    assert_eq!(
        mermaid,
        concat!(
            "flowchart TD\n",
            "    n0[\"0#35;#quot;Ada\"]\n",
            "    n1[\"1#35;#quot;B#quot;ob\"]\n",
            "    n0 -- \"cost#124;7\" --> n1\n",
            "    n0 -- \"cost#124;8\" --> n1\n",
        )
    );
    let escaped = graph
        .mermaid_with(|_| "line\\\nnext".into(), |_| "".into())?
        .to_string();
    assert!(escaped.contains("line#92;<br/>next"));
    Ok(())
}

#[test]
fn mermaid_renders_default_labels_and_isolated_nodes() -> Result<(), GraphError> {
    let graph = ColumnarGraph::from_parts([(), (), ()], [(0_usize, 1_usize)])?;
    assert_eq!(
        graph.mermaid()?.to_string(),
        concat!(
            "flowchart TD\n",
            "    n0[\"0\"]\n",
            "    n1[\"1\"]\n",
            "    n2[\"2\"]\n",
            "    n0 -- \"0\" --> n1\n",
        )
    );
    Ok(())
}

#[test]
fn arrow_labels_and_store_failures_work_in_both_formats() -> Result<(), GraphError> {
    use arrow::array::record_batch;
    use rxgraph::{EdgeId, native::GraphStore};
    let graph = ColumnarGraph::from_arrow(
        record_batch![("id", UInt64, [0, 1]), ("name", Utf8, ["a", "b"])].unwrap(),
        record_batch![
            ("id", UInt64, [0]),
            ("src", UInt64, [0]),
            ("dest", UInt64, [1]),
            ("cost", UInt64, [5])
        ]
        .unwrap(),
    )?;
    let node =
        |n: &rxgraph::Node<rxgraph::ArrowRow<'_>>| n.payload.string("name").unwrap().unwrap();
    let edge = |e: &rxgraph::Edge<rxgraph::ArrowRow<'_>>| {
        e.payload.u64("cost").unwrap().unwrap().to_string()
    };
    assert!(
        graph
            .dot_with(node, edge)?
            .to_string()
            .contains("n0 -> n1 [label=\"5\"]")
    );
    assert!(
        graph
            .mermaid_with(node, edge)?
            .to_string()
            .contains("n0 -- \"5\" --> n1")
    );
    struct BadStore;
    impl GraphStore for BadStore {
        type Node = ();
        type Edge = ();
        fn node(&self, _: NodeId) -> Result<&(), GraphError> {
            Err(GraphError::message("node failed"))
        }
        fn edge(&self, _: EdgeId) -> Result<&(), GraphError> {
            Ok(&())
        }
    }
    let bad = graph.with_store(BadStore)?;
    assert_eq!(bad.dot().unwrap_err().to_string(), "node failed");
    assert_eq!(bad.mermaid().unwrap_err().to_string(), "node failed");
    Ok(())
}
