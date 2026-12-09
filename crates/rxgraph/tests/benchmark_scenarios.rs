#[allow(dead_code)]
#[path = "../benches/stateful_fixture.rs"]
mod stateful_fixture;
#[allow(dead_code)]
#[path = "../benches/topology_fixture.rs"]
mod topology_fixture;

use petgraph::graph::{DiGraph, NodeIndex};
use rxgraph::Graph;
use std::collections::VecDeque;
use topology_fixture::Scenario;

fn scenario(n: usize, shape: &str, order: &str) -> Scenario {
    Scenario::new(
        n,
        "shortest".into(),
        shape.into(),
        order.into(),
        false,
        20261208,
    )
    .unwrap()
}

#[test]
fn generated_graphs_and_shortest_paths_match_an_independent_bfs() {
    for n in 2..100 {
        for shape in ["chain", "branching", "cyclic", "hub", "disconnected"] {
            let sorted = scenario(n, shape, "sorted");
            let shuffled = scenario(n, shape, "shuffled");
            let mut first = sorted.edges.clone();
            let mut second = shuffled.edges.clone();
            first.sort_unstable();
            second.sort_unstable();
            assert_eq!(first, second, "{shape} {n}");
            assert!(
                first.windows(2).all(|pair| pair[0] != pair[1]),
                "duplicate {shape} {n}"
            );
            let mut adjacency = vec![Vec::new(); n];
            for &(u, v) in &sorted.edges {
                assert!(sorted.contains_edge(u as usize, v as usize));
                adjacency[u as usize].push(v as usize);
            }
            let mut distance = vec![usize::MAX; n];
            distance[0] = 0;
            let mut queue = VecDeque::from([0]);
            while let Some(u) = queue.pop_front() {
                for &v in &adjacency[u] {
                    if distance[v] == usize::MAX {
                        distance[v] = distance[u] + 1;
                        queue.push_back(v);
                    }
                }
            }
            let length = (distance[n - 1] != usize::MAX).then(|| distance[n - 1] + 1);
            assert_eq!(sorted.shortest_len(), length, "{shape} {n}");
            assert_eq!(
                distance.iter().filter(|&&v| v != usize::MAX).count(),
                sorted.reachable(),
                "{shape} {n}"
            );
            for (u, neighbors) in adjacency.iter().enumerate() {
                for v in 0..n {
                    assert_eq!(
                        sorted.contains_edge(u, v),
                        neighbors.contains(&v),
                        "{shape} {n} {u}->{v}"
                    );
                }
            }
        }
    }
}

#[test]
fn stateful_traversals_match_ordered_oracle() {
    use rxgraph::TraversalStrategy;

    // The oracle stores whole paths and independently computes the transition.
    fn oracle(n: usize, edges: &[(usize, usize)]) -> Vec<(Vec<usize>, Vec<usize>, u64)> {
        let mut adjacency = vec![Vec::new(); n];
        for (id, &(src, dest)) in edges.iter().enumerate() {
            adjacency[src].push((id, dest));
        }
        let mut queue = VecDeque::from([(vec![0], Vec::new(), 0_u64)]);
        let mut results = Vec::new();
        while let Some((nodes, path_edges, state)) = queue.pop_front() {
            let src = *nodes.last().unwrap();
            for &(id, dest) in &adjacency[src] {
                let next = state + 1 + ((src as u64 * 31 + dest as u64 * 17) % 5);
                if nodes.contains(&dest) || next > 22 || (dest as u64 ^ next) % 13 == 0 {
                    continue;
                }
                let mut child_nodes = nodes.clone();
                let mut child_edges = path_edges.clone();
                child_nodes.push(dest);
                child_edges.push(id);
                if child_edges.len() == 6 {
                    results.push((child_nodes, child_edges, next));
                } else {
                    queue.push_back((child_nodes, child_edges, next));
                }
            }
        }
        results
    }
    fn check(n: usize, edges: Vec<(usize, usize)>) {
        let graph = Graph::from_parts(std::iter::repeat_n((), n), edges.clone()).unwrap();
        let mut pet = DiGraph::<(), ()>::with_capacity(n, edges.len());
        for _ in 0..n {
            pet.add_node(());
        }
        for &(u, v) in edges.iter().rev() {
            pet.add_edge(NodeIndex::new(u), NodeIndex::new(v), ());
        }
        let expected = oracle(n, &edges);
        assert!(!expected.is_empty());
        for strategy in [
            TraversalStrategy::BreadthFirst,
            TraversalStrategy::DepthFirst,
        ] {
            let rx: Vec<_> = stateful_fixture::rxgraph(&graph, strategy)
                .unwrap()
                .into_iter()
                .map(|p| {
                    (
                        p.nodes.iter().map(|x| x.0).collect(),
                        p.edges.iter().map(|x| x.0).collect(),
                        p.state,
                    )
                })
                .collect();
            let other: Vec<_> = stateful_fixture::petgraph(&pet, strategy)
                .into_iter()
                .map(|p| {
                    (
                        p.nodes,
                        p.edges.into_iter().map(|id| edges.len() - 1 - id).collect(),
                        p.state,
                    )
                })
                .collect();
            assert_eq!(rx, expected);
            assert_eq!(other, expected);
        }
    }
    for order in ["sorted", "shuffled"] {
        let fixture = scenario(10000, "branching", order);
        check(
            fixture.n,
            fixture
                .edges
                .into_iter()
                .map(|(u, v)| (u as usize, v as usize))
                .collect(),
        );
    }
    // Includes a self-loop, cycles and parallel edges with distinct IDs.
    let mut cyclic = Vec::new();
    for src in 0..9 {
        cyclic.extend([
            (src, src),
            (src, (src + 1) % 9),
            (src, (src + 2) % 9),
            (src, (src + 1) % 9),
        ]);
    }
    check(9, cyclic);
}

#[test]
fn shuffle_seeds_change_order_without_changing_edges() {
    let first = Scenario::new(
        1000,
        "bfs".into(),
        "branching".into(),
        "shuffled".into(),
        false,
        41,
    )
    .unwrap();
    let second = Scenario::new(
        1000,
        "bfs".into(),
        "branching".into(),
        "shuffled".into(),
        false,
        42,
    )
    .unwrap();
    assert_ne!(first.edges, second.edges);
    let mut first_edges = first.edges;
    let mut second_edges = second.edges;
    first_edges.sort_unstable();
    second_edges.sort_unstable();
    assert_eq!(first_edges, second_edges);
}

#[test]
fn large_offsets_and_wrapped_edges_have_correct_shortest_distances() {
    for n in [997, 998, 1000, 10_000] {
        for shape in ["chain", "branching", "cyclic", "hub", "disconnected"] {
            let fixture = scenario(n, shape, "sorted");
            let mut adjacency = vec![Vec::new(); n];
            for &(u, v) in &fixture.edges {
                adjacency[u as usize].push(v as usize);
            }
            let mut distances = vec![usize::MAX; n];
            distances[0] = 0;
            let mut queue = VecDeque::from([0]);
            while let Some(u) = queue.pop_front() {
                for &v in &adjacency[u] {
                    if distances[v] == usize::MAX {
                        distances[v] = distances[u] + 1;
                        queue.push_back(v);
                    }
                }
            }
            let expected = (distances[n - 1] != usize::MAX).then(|| distances[n - 1] + 1);
            assert_eq!(fixture.shortest_len(), expected, "{shape} with {n} nodes");
        }
    }
}
