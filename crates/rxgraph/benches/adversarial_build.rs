//! Source ordering, sparse identities and late validation failures.
use anyhow::Result;
use petgraph::graph::{DiGraph, NodeIndex};
use rxgraph::Graph;
use std::{env, hint::black_box, time::Instant};

fn main() -> Result<()> {
    let case = env::var("RXGRAPH_ADVERSARIAL_CASE")?;
    let library = env::var("RXGRAPH_MEMORY_LIBRARY")?;
    anyhow::ensure!(
        matches!(
            case.as_str(),
            "grouped" | "late_unsorted" | "reverse_sources"
        ),
        "case relies on external IDs, which graph-local construction no longer accepts"
    );
    let n: usize = env::var("RXGRAPH_PETGRAPH_NODES")
        .unwrap_or_else(|_| "200000".into())
        .parse()?;
    anyhow::ensure!(n > 2);
    let sparse_nodes = case == "sparse_nodes";
    let node_id = |id: usize| {
        if sparse_nodes {
            id as u64 * 2 + 10
        } else {
            id as u64
        }
    };
    let mut pairs: Vec<_> = (0..n)
        .flat_map(|src| [(src, (src + 1) % n), (src, (src + 7) % n)])
        .collect();
    match case.as_str() {
        "late_unsorted" => {
            let len = pairs.len();
            pairs.swap(len - 1, len - 3);
        }
        "reverse_sources" => pairs.reverse(),
        "sparse_nodes" | "sparse_edges" | "late_sparse_edge" | "duplicate_edge" | "grouped" => (),
        _ => anyhow::bail!("unknown case"),
    }
    let mut edges: Vec<_> = pairs
        .into_iter()
        .enumerate()
        .map(|(id, (src, dest))| {
            let edge_id = if case == "sparse_edges" {
                id as u64 * 2 + 1
            } else {
                id as u64
            };
            (edge_id, node_id(src), node_id(dest))
        })
        .collect();
    let last = edges.len() - 1;
    if case == "late_sparse_edge" {
        edges[last].0 += 10;
    }
    if case == "duplicate_edge" {
        edges[last].0 = 0;
    }
    let start = Instant::now();
    let count = if library == "rxgraph" {
        let result = Graph::from_parts(
            std::iter::repeat_n((), n),
            edges
                .iter()
                .map(|&(_, src, dest)| (src as usize, dest as usize)),
        );
        if case == "duplicate_edge" {
            anyhow::ensure!(result.is_err());
            0
        } else {
            black_box(result?).edge_count()
        }
    } else if library == "petgraph" && case != "duplicate_edge" {
        let mut graph = DiGraph::<(), ()>::with_capacity(n, edges.len());
        for _ in 0..n {
            graph.add_node(());
        }
        for &(_, src, dst) in &edges {
            let index = |v: u64| {
                if sparse_nodes {
                    ((v - 10) / 2) as usize
                } else {
                    v as usize
                }
            };
            graph.add_edge(NodeIndex::new(index(src)), NodeIndex::new(index(dst)), ());
        }
        black_box(graph.edge_count())
    } else {
        anyhow::bail!("unsupported case for library");
    };
    if case != "duplicate_edge" {
        anyhow::ensure!(count == edges.len());
    }
    println!(
        "{}",
        serde_json::json!({"case":case,"library":library,"nodes":n,"edges":edges.len(),"seconds":start.elapsed().as_secs_f64()})
    );
    Ok(())
}
