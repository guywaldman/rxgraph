use rxgraph::{Graph, NodeId};

#[test]
fn incremental_reads_match_rebuilt_graphs() -> Result<(), rxgraph::GraphError> {
    let n = 12usize;
    let mut graph = Graph::<usize, usize>::new()?;
    for node in 0..n {
        graph.add_node(node);
    }
    let mut edges = Vec::new();
    let mut seed = 0x1234_5678_u64;
    for step in 0..90usize {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let source = ((seed >> 32) as usize) % n;
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let target = ((seed >> 32) as usize) % n;
        assert_eq!(
            graph.add_edge(NodeId(source), NodeId(target), step)?,
            NodeId(step)
        );
        edges.push((NodeId(source), NodeId(target), step));
        if step % 7 != 0 {
            continue;
        }
        let rebuilt = Graph::from_parts(0..n, edges.iter().copied())?;
        for start in 0..n {
            assert_eq!(graph.bfs(start, None)?, rebuilt.bfs(start, None)?);
            assert_eq!(graph.dfs(start, None)?, rebuilt.dfs(start, None)?);
            for dest in 0..n {
                assert_eq!(
                    graph.shortest_path(start, dest)?,
                    rebuilt.shortest_path(start, dest)?
                );
            }
        }
        let actual = graph
            .edges()
            .map(|e| e.map(|e| (e.id, e.source, e.destination, *e.payload)))
            .collect::<Result<Vec<_>, _>>()?;
        let expected = rebuilt
            .edges()
            .map(|e| e.map(|e| (e.id, e.source, e.destination, *e.payload)))
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(actual, expected);
        if step % 14 == 0 {
            assert_eq!(
                graph.in_degrees().collect::<Vec<_>>(),
                rebuilt.in_degrees().collect::<Vec<_>>()
            );
        }
        assert!(graph.add_edge(NodeId(n), NodeId(0), 0).is_err());
        assert_eq!(graph.edge_count(), edges.len());
    }
    Ok(())
}
