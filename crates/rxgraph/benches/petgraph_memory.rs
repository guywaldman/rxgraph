//! One graph and one operation per process, for peak-RSS comparisons.
use anyhow::Result;
use petgraph::{
    graph::{DiGraph, NodeIndex},
    visit::Bfs,
};
use rxgraph::Graph;
use std::{env, hint::black_box, time::Instant};

fn main() -> Result<()> {
    let library = env::var("RXGRAPH_MEMORY_LIBRARY")?;
    let operation = env::var("RXGRAPH_MEMORY_OPERATION")?;
    let n: usize = env::var("RXGRAPH_PETGRAPH_NODES")
        .unwrap_or_else(|_| "200000".into())
        .parse()?;
    anyhow::ensure!(n > 0 && (operation == "build" || operation == "search"));
    let edges: Vec<_> = (0..n)
        .flat_map(|src| {
            [1, 7, 97, 997].into_iter().filter_map(move |offset| {
                (src + offset < n).then_some((src as u64, (src + offset) as u64))
            })
        })
        .enumerate()
        .map(|(id, (src, dest))| (id as u64, src, dest))
        .collect();
    let start = Instant::now();
    let (build, search, count) = if library == "rxgraph" {
        let graph = Graph::from_parts(
            std::iter::repeat_n((), n),
            edges
                .iter()
                .map(|&(_, src, dest)| (src as usize, dest as usize)),
        )?;
        let build = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let count = if operation == "search" {
            black_box(graph.bfs(0_usize, None)?).len()
        } else {
            graph.node_count()
        };
        (build, start.elapsed().as_secs_f64(), count)
    } else if library == "petgraph" {
        let mut graph = DiGraph::<(), ()>::with_capacity(n, edges.len());
        for _ in 0..n {
            graph.add_node(());
        }
        for &(_, src, dest) in &edges {
            graph.add_edge(
                NodeIndex::new(src as usize),
                NodeIndex::new(dest as usize),
                (),
            );
        }
        let build = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let count = if operation == "search" {
            let mut walk = Bfs::new(&graph, NodeIndex::new(0));
            let mut result = Vec::new();
            while let Some(node) = walk.next(&graph) {
                result.push(node.index());
            }
            black_box(result).len()
        } else {
            graph.node_count()
        };
        (build, start.elapsed().as_secs_f64(), count)
    } else {
        anyhow::bail!("unknown library {library}");
    };
    anyhow::ensure!(count == n);
    println!(
        "{}",
        serde_json::json!({"library": library, "operation": operation, "nodes": n, "edges": edges.len(), "build_seconds": build, "search_seconds": search, "result_count": count})
    );
    Ok(())
}
