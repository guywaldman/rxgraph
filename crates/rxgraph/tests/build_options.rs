use arrow::array::record_batch;
use rxgraph::{BuildOptions, ColumnarGraph, Graph, NodeId};

#[test]
fn low_memory_build_preserves_edge_ids_order_and_payloads() -> Result<(), rxgraph::GraphError> {
    // The first edges are grouped, then the rest are shuffled across many sources.
    let edges: Vec<_> = (0..600usize)
        .map(|i| {
            let source = if i < 5 { i } else { (i * 37) % 101 };
            (source, (i * 13 + 7) % 101, i)
        })
        .collect();
    let graph: Graph<usize, usize> = Graph::from_parts(0..101, edges.clone())?;
    let low: Graph<usize, usize> =
        Graph::from_parts_with_options(0..101, edges.clone(), BuildOptions { low_memory: true })?;
    let rows = |g: &Graph<usize, usize>| {
        g.edges()
            .map(|edge| edge.map(|e| (e.id, e.source, e.destination, *e.payload)))
            .collect::<Result<Vec<_>, _>>()
    };
    let mut expected: Vec<_> = edges
        .iter()
        .enumerate()
        .map(|(id, &(src, dst, value))| (NodeId(id), NodeId(src), NodeId(dst), value))
        .collect();
    expected.sort_by_key(|e| e.1);
    assert_eq!(rows(&graph)?, expected);
    assert_eq!(rows(&low)?, expected);
    assert_eq!(graph.bfs(0usize, None)?, low.bfs(0usize, None)?);
    assert!(
        Graph::<usize, usize>::from_parts_with_options(
            [0],
            [(0usize, 1usize, 1)],
            BuildOptions { low_memory: true }
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn arrow_low_memory_build_preserves_topology() -> Result<(), rxgraph::GraphError> {
    let nodes = record_batch![("id", UInt64, vec![0, 1, 2, 3])].unwrap();
    let edges = record_batch![
        ("id", UInt64, vec![0, 1, 2, 3]),
        ("src", UInt64, vec![2, 0, 0, 1]),
        ("dest", UInt64, vec![3, 2, 1, 3])
    ]
    .unwrap();
    let normal = ColumnarGraph::from_arrow(nodes.clone(), edges.clone())?;
    let low =
        ColumnarGraph::from_arrow_with_options(nodes, edges, BuildOptions { low_memory: true })?;
    assert_eq!(normal.bfs(0usize, None)?, low.bfs(0usize, None)?);
    assert_eq!(
        low.bfs(0usize, None)?,
        vec![NodeId(0), NodeId(2), NodeId(1), NodeId(3)]
    );
    Ok(())
}

#[test]
fn custom_rows_must_opt_in_to_low_memory() -> Result<(), rxgraph::GraphError> {
    struct Row;
    struct EdgeRow;
    impl rxgraph::GraphRows<EdgeRow> for Row {
        type Output = usize;
        type Node = ();
        type Edge = ();

        fn build(
            nodes: impl IntoIterator<Item = Self>,
            _edges: impl IntoIterator<Item = EdgeRow>,
        ) -> Result<usize, rxgraph::GraphError> {
            Ok(nodes.into_iter().count())
        }
    }
    assert_eq!(
        ColumnarGraph::from_parts_with_options([Row], [EdgeRow], BuildOptions::default())?,
        1
    );
    assert!(
        ColumnarGraph::from_parts_with_options([Row], [EdgeRow], BuildOptions { low_memory: true })
            .is_err()
    );
    Ok(())
}
