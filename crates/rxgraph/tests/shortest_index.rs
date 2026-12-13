use rxgraph::{Graph, NodeId};

#[test]
fn index_handles_ties_self_loops_parallel_edges_and_disconnected_nodes() {
    let graph = Graph::from_parts(
        [(); 7],
        [
            (0_usize, 0_usize),
            (0, 2),
            (0, 1),
            (0, 2),
            (1, 5),
            (2, 5),
            (3, 0),
        ],
    )
    .unwrap();
    let index = graph.shortest_path_index(5_usize).unwrap();
    assert_eq!(
        index.path(&graph, 0_usize).unwrap(),
        Some(vec![NodeId(0), NodeId(2), NodeId(5)])
    );
    assert_eq!(
        index.path(&graph, 3_usize).unwrap(),
        Some(vec![NodeId(3), NodeId(0), NodeId(2), NodeId(5)])
    );
    assert_eq!(index.path(&graph, 5_usize).unwrap(), Some(vec![NodeId(5)]));
    assert_eq!(index.path(&graph, 4_usize).unwrap(), None);
    assert!(index.path(&graph, 7_usize).is_err());
    assert!(graph.shortest_path_index(7_usize).is_err());
}

#[test]
fn index_matches_forward_bfs_and_rejects_other_topologies() {
    for n in [2, 7, 17, 30] {
        for seed in 0..8_u64 {
            let mut state = seed + 1;
            let mut edges = Vec::new();
            for _ in 0..n * 3 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let src = (state >> 32) as usize % n;
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let dst = (state >> 32) as usize % n;
                edges.push((src, dst));
            }
            let mut graph = Graph::from_parts(
                std::iter::repeat_n(0_u8, n),
                edges.into_iter().map(|(src, dst)| (src, dst, ())),
            )
            .unwrap();
            for target in 0..n {
                let index = graph.shortest_path_index(target).unwrap();
                for source in 0..n {
                    assert_eq!(
                        index.path(&graph, source).unwrap(),
                        graph.shortest_path(source, target).unwrap()
                    );
                }
                assert!(index.path(&graph, n).is_err());
            }
            let index = graph.shortest_path_index(0_usize).unwrap();
            graph.add_node(0);
            assert!(index.path(&graph, NodeId(0)).is_err());
        }
    }
}
