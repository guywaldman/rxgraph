//! One graph and one operation per process, for peak-RSS comparisons.
use anyhow::{Context, Result};
use petgraph::{
    graph::{DiGraph, NodeIndex},
    visit::{Bfs, Dfs},
};
use rxgraph::Graph;
use std::{env, hint::black_box, time::Instant};

fn shortest_path(graph: &DiGraph<(), ()>, n: usize) -> Option<Vec<usize>> {
    let mut parent = vec![u32::MAX; n];
    let mut queue = vec![NodeIndex::new(0)];
    parent[0] = 0;
    let mut head = 0;
    while head < queue.len() && parent[n - 1] == u32::MAX {
        let source = queue[head];
        head += 1;
        for dest in graph.neighbors(source) {
            let index = dest.index();
            if parent[index] != u32::MAX {
                continue;
            }
            parent[index] = source.index() as u32;
            if index == n - 1 {
                break;
            }
            queue.push(dest);
        }
    }
    if parent[n - 1] == u32::MAX {
        return None;
    }
    let mut path = vec![n - 1];
    while *path.last()? != 0 {
        path.push(parent[*path.last()?] as usize);
    }
    path.reverse();
    Some(path)
}

mod topology_fixture;
use topology_fixture::Scenario;

fn main() -> Result<()> {
    let library = env::var("RXGRAPH_MEMORY_LIBRARY")?;
    let scenario = Scenario::from_env()?;
    let n = scenario.n;
    let operation = &scenario.operation;
    let edges = &scenario.edges;
    let start = Instant::now();
    let (build, elapsed, count) = if library == "rxgraph" {
        let graph = Graph::from_parts(
            std::iter::repeat_n((), n),
            edges
                .iter()
                .map(|&(src, dest)| (src as usize, dest as usize)),
        )?;
        let build = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let (result, elapsed) = match operation.as_str() {
            "bfs" => {
                let result = black_box(graph.bfs(0_usize, None)?);
                (result, start.elapsed().as_secs_f64())
            }
            "dfs" => {
                let result = black_box(graph.dfs(0_usize, None)?);
                (result, start.elapsed().as_secs_f64())
            }
            "shortest" => {
                let result = black_box(graph.shortest_path(0_usize, n - 1)?.context("no path")?);
                (result, start.elapsed().as_secs_f64())
            }
            _ => (Vec::new(), 0.0),
        };
        let count = if operation == "shortest" {
            scenario.validate_path(result.iter().map(|id| id.0))?
        } else if operation == "build" {
            graph.node_count()
        } else {
            result.len()
        };
        (build, elapsed, count)
    } else if library == "petgraph" {
        let mut graph = DiGraph::<(), ()>::with_capacity(n, edges.len());
        for _ in 0..n {
            graph.add_node(());
        }
        for &(src, dest) in edges {
            graph.add_edge(
                NodeIndex::new(src as usize),
                NodeIndex::new(dest as usize),
                (),
            );
        }
        let build = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let (result, elapsed) = match operation.as_str() {
            "bfs" => {
                let mut walk = Bfs::new(&graph, NodeIndex::new(0));
                let mut result = Vec::new();
                while let Some(node) = walk.next(&graph) {
                    result.push(node.index());
                }
                (black_box(result), start.elapsed().as_secs_f64())
            }
            "dfs" => {
                let mut walk = Dfs::new(&graph, NodeIndex::new(0));
                let mut result = Vec::new();
                while let Some(node) = walk.next(&graph) {
                    result.push(node.index());
                }
                (black_box(result), start.elapsed().as_secs_f64())
            }
            "shortest" => {
                let result = black_box(shortest_path(&graph, n).context("no path")?);
                (result, start.elapsed().as_secs_f64())
            }
            _ => (Vec::new(), 0.0),
        };
        let count = if operation == "shortest" {
            scenario.validate_path(result.iter().copied())?
        } else if operation == "build" {
            graph.node_count()
        } else {
            result.len()
        };
        (build, elapsed, count)
    } else {
        anyhow::bail!("unknown library {library}");
    };
    black_box(edges);
    scenario.report(&library, build, elapsed, count)
}
