//! Compare one-at-a-time and batched construction of mutable typed graphs.
use anyhow::Result;
use petgraph::graph::{DiGraph, NodeIndex};
use rxgraph::{Graph, GraphId};
use std::{env, hint::black_box, time::Instant};

fn main() -> Result<()> {
    let mode = env::var("RXGRAPH_MUTATION_MODE")?;
    let n: u64 = env::var("RXGRAPH_MUTATION_NODES")
        .unwrap_or_else(|_| "2000".into())
        .parse()?;
    anyhow::ensure!(n > 1);
    let start = Instant::now();
    let count = match mode.as_str() {
        "batch" => {
            let mut graph = Graph::new::<u64, u64>()?;
            graph.extend(
                0..n,
                (0..n - 1).map(|id| (GraphId(id as usize), GraphId(id as usize + 1), id)),
            )?;
            black_box(graph.node_count())
        }
        "single" => {
            let mut graph = Graph::new::<u64, u64>()?;
            for id in 0..n {
                graph.add_node(id);
            }
            for id in 0..n - 1 {
                graph.add_edge(GraphId(id as usize), GraphId(id as usize + 1), id)?;
            }
            black_box(graph.node_count())
        }
        "petgraph" => {
            let mut graph = DiGraph::<u64, u64>::with_capacity(n as usize, n as usize - 1);
            for id in 0..n {
                graph.add_node(id);
            }
            for id in 0..n - 1 {
                graph.add_edge(
                    NodeIndex::new(id as usize),
                    NodeIndex::new(id as usize + 1),
                    id,
                );
            }
            black_box(graph.node_count())
        }
        _ => anyhow::bail!("unknown mode"),
    };
    anyhow::ensure!(count == n as usize);
    println!(
        "{}",
        serde_json::json!({"mode":mode,"nodes":n,"seconds":start.elapsed().as_secs_f64()})
    );
    Ok(())
}
