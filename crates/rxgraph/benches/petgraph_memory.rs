//! One graph and one operation per process, for peak-RSS comparisons.
use anyhow::{Context, Result, ensure};
use petgraph::{
    graph::{DiGraph, NodeIndex},
    visit::{Bfs, Dfs},
};
use rayon::prelude::*;
use rxgraph::Graph;
use std::{env, hint::black_box, time::Instant};

mod topology_fixture;
use topology_fixture::Scenario;

fn petgraph_shortest_path(graph: &DiGraph<(), ()>, n: usize) -> Option<Vec<usize>> {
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

fn search_batch<T: Send>(
    scenario: &Scenario,
    threads: usize,
    search: impl Fn() -> Result<Vec<T>> + Sync + Send,
    id: impl Fn(&T) -> usize,
) -> Result<(f64, usize)> {
    let start = Instant::now();
    let results = if threads == 1 {
        vec![search()?]
    } else {
        (0..threads)
            .into_par_iter()
            .map(|_| search())
            .collect::<Result<Vec<_>>>()?
    };
    let elapsed = start.elapsed().as_secs_f64();
    let mut expected = None;
    for result in black_box(&results) {
        let count = if scenario.operation == "shortest" {
            scenario.validate_path(result.iter().map(&id))?
        } else {
            result.len()
        };
        ensure!(
            expected.is_none_or(|n| n == count),
            "concurrent results differ"
        );
        expected = Some(count);
    }
    Ok((elapsed, expected.context("missing result")?))
}

fn main() -> Result<()> {
    let library = env::var("RXGRAPH_MEMORY_LIBRARY")?;
    let scenario = Scenario::from_env()?;
    let n = scenario.n;
    let operation = scenario.operation.as_str();
    let threads: usize = env::var("RXGRAPH_BENCH_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    ensure!(threads > 0, "thread count must be positive");
    if threads > 1 {
        ensure!(operation != "build", "parallel build is not supported");
        ensure!(
            rayon::current_num_threads() == threads,
            "Rayon thread count differs"
        );
    }
    let start = Instant::now();
    let (build, elapsed, count) = if library == "rxgraph" {
        let graph = Graph::from_parts(
            std::iter::repeat_n((), n),
            scenario
                .edges
                .iter()
                .map(|&(src, dest)| (src as usize, dest as usize)),
        )?;
        let build = start.elapsed().as_secs_f64();
        let (elapsed, count) = if operation == "build" {
            (0.0, graph.node_count())
        } else {
            search_batch(
                &scenario,
                threads,
                || match operation {
                    "bfs" => Ok(graph.bfs(0_usize, None)?),
                    "dfs" => Ok(graph.dfs(0_usize, None)?),
                    "shortest" => Ok(graph.shortest_path(0_usize, n - 1)?.context("no path")?),
                    _ => unreachable!(),
                },
                |id| id.0,
            )?
        };
        (build, elapsed, count)
    } else if library == "petgraph" {
        let mut graph = DiGraph::<(), ()>::with_capacity(n, scenario.edges.len());
        for _ in 0..n {
            graph.add_node(());
        }
        let add = |graph: &mut DiGraph<(), ()>, &(src, dest): &(u32, u32)| {
            graph.add_edge(
                NodeIndex::new(src as usize),
                NodeIndex::new(dest as usize),
                (),
            );
        };
        if matches!(operation, "bfs" | "shortest") {
            // petgraph visits neighbors in reverse insertion order; match rxgraph's BFS order.
            for group in scenario.edges.chunk_by(|left, right| left.0 == right.0) {
                for edge in group.iter().rev() {
                    add(&mut graph, edge);
                }
            }
        } else {
            for edge in &scenario.edges {
                add(&mut graph, edge);
            }
        }
        let build = start.elapsed().as_secs_f64();
        let (elapsed, count) = if operation == "build" {
            (0.0, graph.node_count())
        } else {
            search_batch(
                &scenario,
                threads,
                || match operation {
                    "bfs" => {
                        let mut walk = Bfs::new(&graph, NodeIndex::new(0));
                        let mut result = Vec::new();
                        while let Some(node) = walk.next(&graph) {
                            result.push(node.index());
                        }
                        Ok(result)
                    }
                    "dfs" => {
                        let mut walk = Dfs::new(&graph, NodeIndex::new(0));
                        let mut result = Vec::new();
                        while let Some(node) = walk.next(&graph) {
                            result.push(node.index());
                        }
                        Ok(result)
                    }
                    "shortest" => petgraph_shortest_path(&graph, n).context("no path"),
                    _ => unreachable!(),
                },
                |id| *id,
            )?
        };
        (build, elapsed, count)
    } else {
        anyhow::bail!("unknown library {library}");
    };
    black_box(&scenario.edges);
    scenario.report(&library, build, elapsed, count)
}
