//! Compare public, serial topology APIs on identical directed graphs.
use rxgraph::ColumnarGraph;
use std::{env, hint::black_box, time::Instant};

use anyhow::{Context, Result};
use petgraph::{
    Direction::{Incoming, Outgoing},
    algo::astar,
    graph::{DiGraph, NodeIndex as PetNode},
    visit::{Bfs, Dfs},
};
use rxgraph::{Graph, NodeId};
use serde_json::{Value, json};

type Edges = Vec<(u64, u64, u64)>;

fn input(n: usize, branching: bool) -> Edges {
    let offsets: &[usize] = if branching { &[1, 7, 97, 997] } else { &[1] };
    let mut edges = Vec::new();
    for source in 0..n {
        for &offset in offsets {
            if source + offset < n {
                edges.push((edges.len() as u64, source as u64, (source + offset) as u64));
            }
        }
    }
    edges
}

fn rxgraph(n: usize, edges: &Edges) -> Result<ColumnarGraph> {
    Ok(Graph::from_parts(
        std::iter::repeat_n((), n),
        edges
            .iter()
            .map(|&(_, src, dest)| (src as usize, dest as usize)),
    )?)
}

fn petgraph(n: usize, edges: &Edges) -> DiGraph<u64, u64> {
    let mut graph = DiGraph::with_capacity(n, edges.len());
    for id in 0..n as u64 {
        graph.add_node(id);
    }
    for &(id, source, dest) in edges {
        graph.add_edge(
            PetNode::new(source as usize),
            PetNode::new(dest as usize),
            id,
        );
    }
    graph
}

fn ids(nodes: Vec<NodeId>) -> Vec<u64> {
    nodes.into_iter().map(|node| node.0 as u64).collect()
}

fn bfs(graph: &DiGraph<u64, u64>) -> Vec<u64> {
    let mut walker = Bfs::new(graph, PetNode::new(0));
    let mut result = Vec::new();
    while let Some(node) = walker.next(graph) {
        result.push(graph[node]);
    }
    result
}

fn dfs(graph: &DiGraph<u64, u64>) -> Vec<u64> {
    let mut walker = Dfs::new(graph, PetNode::new(0));
    let mut result = Vec::new();
    while let Some(node) = walker.next(graph) {
        result.push(graph[node]);
    }
    result
}

fn shortest(graph: &DiGraph<u64, u64>, target: usize) -> Vec<u64> {
    astar(
        graph,
        PetNode::new(0),
        |n| n.index() == target,
        |_| 1_u64,
        |_| 0,
    )
    .expect("reachable target")
    .1
    .into_iter()
    .map(|node| graph[node])
    .collect()
}

// Petgraph has no dedicated unweighted shortest-path API; use its adjacency
// with the same BFS/parent approach as rxgraph for an algorithm-matched case.
fn shortest_bfs(graph: &DiGraph<u64, u64>, target: usize) -> Vec<u64> {
    let mut parent = vec![usize::MAX; graph.node_count()];
    let mut queue = vec![0];
    parent[0] = 0;
    let mut head = 0;
    while head < queue.len() {
        let node = queue[head];
        head += 1;
        for next in graph.neighbors(PetNode::new(node)) {
            let next = next.index();
            if parent[next] != usize::MAX {
                continue;
            }
            parent[next] = node;
            if next == target {
                let mut path = vec![target];
                let mut current = target;
                while current != 0 {
                    current = parent[current];
                    path.push(current);
                }
                path.reverse();
                return path
                    .into_iter()
                    .map(|index| graph[PetNode::new(index)])
                    .collect();
            }
            queue.push(next);
        }
    }
    panic!("unreachable target")
}

fn valid_path(path: &[u64], n: usize, branching: bool) -> bool {
    path.first() == Some(&0)
        && path.last() == Some(&((n - 1) as u64))
        && path.windows(2).all(|pair| {
            let diff = pair[1] - pair[0];
            diff == 1 || (branching && [7, 97, 997].contains(&diff))
        })
}

fn measure<F, G, V, R, P>(mut rx: F, mut pet: G, validate: V, runs: usize) -> Result<Value>
where
    F: FnMut() -> Result<R>,
    G: FnMut() -> P,
    V: Fn(&R, &P) -> bool,
{
    let mut rx_samples = Vec::new();
    let mut pet_samples = Vec::new();
    for round in 0..runs + 3 {
        let (r, p) = if round % 2 == 0 {
            let start = Instant::now();
            let r = black_box(rx()?);
            let rt = start.elapsed();
            let start = Instant::now();
            let p = black_box(pet());
            let pt = start.elapsed();
            ((r, rt), (p, pt))
        } else {
            let start = Instant::now();
            let p = black_box(pet());
            let pt = start.elapsed();
            let start = Instant::now();
            let r = black_box(rx()?);
            let rt = start.elapsed();
            ((r, rt), (p, pt))
        };
        anyhow::ensure!(validate(&r.0, &p.0), "results differ");
        if round >= 3 {
            rx_samples.push(r.1.as_secs_f64());
            pet_samples.push(p.1.as_secs_f64());
        }
    }
    let median = |samples: &[f64]| {
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 2]
    };
    Ok(
        json!({"rxgraph_seconds": median(&rx_samples), "petgraph_seconds": median(&pet_samples),
        "rxgraph_samples_seconds": rx_samples, "petgraph_samples_seconds": pet_samples}),
    )
}

fn main() -> Result<()> {
    let n: usize = env::var("RXGRAPH_PETGRAPH_NODES")
        .unwrap_or_else(|_| "50000".into())
        .parse()?;
    let runs: usize = env::var("RXGRAPH_PETGRAPH_RUNS")
        .unwrap_or_else(|_| "15".into())
        .parse()?;
    anyhow::ensure!(
        n >= 2 && runs > 0 && runs % 2 == 1,
        "need at least 2 nodes and an odd positive run count"
    );
    let mut results = serde_json::Map::new();
    for (name, branching) in [("chain", false), ("branching", true)] {
        let edges = input(n, branching);
        let rx = rxgraph(n, &edges)?;
        let pet = petgraph(n, &edges);
        let same_set = |a: &Vec<NodeId>, b: &Vec<u64>| {
            let mut a = ids(a.clone());
            let mut b = b.to_vec();
            a.sort_unstable();
            b.sort_unstable();
            a == b
        };
        let build = measure(
            || {
                let graph = black_box(rxgraph(n, &edges)?);
                Ok(vec![graph.node_count() as u64, graph.edge_count() as u64])
            },
            || {
                let graph = black_box(petgraph(n, &edges));
                vec![graph.node_count() as u64, graph.edge_count() as u64]
            },
            |a, b| a == b,
            runs,
        )?;
        let bfs = measure(|| Ok(rx.bfs(0_usize, None)?), || bfs(&pet), same_set, runs)?;
        let dfs = measure(|| Ok(rx.dfs(0_usize, None)?), || dfs(&pet), same_set, runs)?;
        let shortest_bfs = measure(
            || {
                rx.shortest_path(0_usize, n - 1)?
                    .context("reachable target")
            },
            || shortest_bfs(&pet, n - 1),
            |a, b| {
                a.len() == b.len()
                    && valid_path(&ids(a.clone()), n, branching)
                    && valid_path(b, n, branching)
            },
            runs,
        )?;
        let shortest_astar = measure(
            || {
                rx.shortest_path(0_usize, n - 1)?
                    .context("reachable target")
            },
            || shortest(&pet, n - 1),
            |a, b| {
                a.len() == b.len()
                    && valid_path(&ids(a.clone()), n, branching)
                    && valid_path(b, n, branching)
            },
            runs,
        )?;
        // Warm rxgraph's lazy degree caches before measuring repeat queries.
        black_box(rx.degrees().collect::<Vec<_>>());
        let degrees = measure(
            || {
                Ok(rx
                    .degrees()
                    .map(|(_, degree)| degree as u64)
                    .collect::<Vec<_>>())
            },
            || {
                pet.node_indices()
                    .map(|node| {
                        (pet.neighbors_directed(node, Outgoing).count()
                            + pet.neighbors_directed(node, Incoming).count())
                            as u64
                    })
                    .collect::<Vec<_>>()
            },
            |a, b| a == b,
            runs,
        )?;
        results.insert(name.into(), json!({"nodes":n,"edges":edges.len(),"build":build,"bfs":bfs,"dfs":dfs,"shortest_bfs":shortest_bfs,"shortest_astar":shortest_astar,"degrees_warm":degrees}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"runs":runs,"warmups":3,"results":results}))?
    );
    Ok(())
}
