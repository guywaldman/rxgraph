use rxgraph::{Graph, NodeId};

fn reference(
    n: usize,
    edges: &[(usize, usize)],
    source: usize,
    target: usize,
) -> Option<Vec<NodeId>> {
    let mut parent = vec![usize::MAX; n];
    let mut queue = vec![source];
    parent[source] = source;
    let mut head = 0;
    while let Some(&node) = queue.get(head) {
        head += 1;
        if node == target {
            break;
        }
        for &(src, dest) in edges {
            if src == node && parent[dest] == usize::MAX {
                parent[dest] = node;
                queue.push(dest);
            }
        }
    }
    if parent[target] == usize::MAX {
        return None;
    }
    let mut path = vec![NodeId(target)];
    let mut current = target;
    while current != source {
        current = parent[current];
        path.push(NodeId(current));
    }
    path.reverse();
    Some(path)
}

#[test]
fn short_paths_preserve_bfs_precedence_and_order() {
    let edges: [(usize, usize); 7] = [(0, 0), (0, 1), (0, 1), (0, 2), (1, 3), (2, 3), (0, 3)];
    let graph = Graph::from_parts([(); 5], edges).unwrap();
    assert_eq!(
        graph.shortest_path(0_usize, 3_usize).unwrap(),
        Some(vec![NodeId(0), NodeId(3)])
    );
    assert_eq!(graph.shortest_path(0_usize, 4_usize).unwrap(), None);

    let edges: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 1), (0, 2), (1, 3), (2, 3)];
    let graph = Graph::from_parts([(); 4], edges).unwrap();
    assert_eq!(
        graph.shortest_path(0_usize, 3_usize).unwrap(),
        Some(vec![NodeId(0), NodeId(1), NodeId(3)])
    );
}

#[test]
fn bounded_probe_falls_back_without_changing_results() {
    let mut wide: Vec<(usize, usize)> = (1..=17).map(|node| (0, node)).collect();
    wide.push((1, 18));
    wide.push((0, 18));
    let graph = Graph::from_parts([(); 19], wide).unwrap();
    assert_eq!(
        graph.shortest_path(0_usize, 18_usize).unwrap(),
        Some(vec![NodeId(0), NodeId(18)])
    );

    let mut deep: Vec<(usize, usize)> = vec![(0, 1)];
    deep.extend((2..=66).map(|node| (1, node)));
    let graph = Graph::from_parts([(); 67], deep).unwrap();
    assert_eq!(
        graph.shortest_path(0_usize, 66_usize).unwrap(),
        Some(vec![NodeId(0), NodeId(1), NodeId(66)])
    );
}

#[test]
fn repeated_high_degree_queries_preserve_paths_and_graph_isolation() {
    let mut edges: Vec<_> = (1..5000).map(|node| (0usize, node)).collect();
    edges.push((1, 5000));
    let graph = Graph::from_parts([(); 5002], edges).unwrap();
    let other = Graph::from_parts([(); 5002], (2..5000).map(|node| (0usize, node))).unwrap();
    for _ in 0..16 {
        assert_eq!(
            graph.shortest_path(0usize, 4999usize).unwrap(),
            Some(vec![NodeId(0), NodeId(4999)])
        );
        assert_eq!(
            graph.shortest_path(0usize, 5000usize).unwrap(),
            Some(vec![NodeId(0), NodeId(1), NodeId(5000)])
        );
        assert_eq!(graph.shortest_path(0usize, 5001usize).unwrap(), None);
        assert_eq!(other.shortest_path(0usize, 1usize).unwrap(), None);
    }
}

#[test]
fn short_path_probes_match_reference_bfs_on_cyclic_multigraphs() {
    for n in [2, 7, 17, 30] {
        for seed in 0..8_u64 {
            let mut state = seed + 1;
            let mut edges = Vec::new();
            for _ in 0..(n * 3) {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let src = ((state >> 32) as usize) % n;
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let dest = ((state >> 32) as usize) % n;
                edges.push((src, dest));
            }
            let graph =
                Graph::from_parts(std::iter::repeat_n((), n), edges.iter().copied()).unwrap();
            for source in 0..n {
                for target in 0..n {
                    assert_eq!(
                        graph.shortest_path(source, target).unwrap(),
                        reference(n, &edges, source, target),
                        "n={n} seed={seed} {source}->{target}"
                    );
                }
            }
        }
    }
}
