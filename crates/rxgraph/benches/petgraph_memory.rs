//! One graph and one operation per process; validation runs outside the timed region.
use anyhow::{Context, Result, ensure};
use petgraph::{
    Direction::Incoming,
    graph::{DiGraph, NodeIndex},
    visit::{Bfs, Dfs, EdgeRef},
};
use rayon::prelude::*;
use rxgraph::{BuildOptions, Graph, GraphPath, NodeId, TraversalStrategy};
use std::{env, hint::black_box, time::Instant};

mod memory_snapshot;
mod stateful_fixture;
mod topology_fixture;
use memory_snapshot::{Memory, memory};
use topology_fixture::Scenario;

fn stateful_strategy(operation: &str) -> TraversalStrategy {
    if operation == "stateful_dfs" {
        TraversalStrategy::DepthFirst
    } else {
        TraversalStrategy::BreadthFirst
    }
}

fn stateful_batch<T>(mut search: impl FnMut() -> Result<T>) -> Result<T> {
    for _ in 1..512 {
        black_box(search()?);
    }
    search()
}

fn petgraph_shortest_path(graph: &DiGraph<(), ()>, n: usize) -> Option<Vec<usize>> {
    let mut parent = vec![u32::MAX; n];
    let mut queue = vec![NodeIndex::new(0)];
    parent[0] = 0;
    let mut head = 0;
    while head < queue.len() {
        let source = queue[head];
        head += 1;
        for dest in graph.neighbors(source) {
            let index = dest.index();
            if parent[index] != u32::MAX {
                continue;
            }
            parent[index] = source.index() as u32;
            if index == n - 1 {
                let mut path = vec![index];
                while *path.last().unwrap() != 0 {
                    path.push(parent[*path.last().unwrap()] as usize);
                }
                path.reverse();
                return Some(path);
            }
            queue.push(dest);
        }
    }
    None
}

fn petgraph_incoming(graph: &DiGraph<(), ()>) -> Vec<usize> {
    let mut seen = vec![false; graph.node_count()];
    let mut queue = vec![0_usize];
    seen[0] = true;
    let mut head = 0;
    while head < queue.len() {
        let node = queue[head];
        head += 1;
        for v in graph.neighbors_directed(NodeIndex::new(node), Incoming) {
            let i = v.index();
            if !seen[i] {
                seen[i] = true;
                queue.push(i);
            }
        }
    }
    queue.remove(0);
    queue
}

enum Outcome {
    RxNodes(Vec<NodeId>),
    PetNodes(Vec<usize>),
    RxPath(Option<Vec<NodeId>>),
    PetPath(Option<Vec<usize>>),
    RxState(Vec<GraphPath<u64>>),
    PetState(Vec<stateful_fixture::Path>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Digest {
    count: usize,
    a: u64,
    b: u64,
}
impl Digest {
    fn new() -> Self {
        Self {
            count: 0,
            a: 0xcbf29ce484222325,
            b: 0x9e3779b97f4a7c15,
        }
    }
    fn push(&mut self, value: usize) {
        self.count += 1;
        self.a = (self.a ^ value as u64).wrapping_mul(0x100000001b3);
        self.b = self.b.rotate_left(7) ^ (value as u64).wrapping_mul(0x9e3779b97f4a7c15);
    }
    fn unordered(&mut self, value: u64) {
        self.count += 1;
        self.a = self.a.wrapping_add(value.wrapping_mul(0x9e3779b97f4a7c15));
        self.b ^= value.rotate_left((value & 63) as u32);
    }
    fn text(self) -> String {
        format!("{}:{:016x}:{:016x}", self.count, self.a, self.b)
    }
}

fn batch(
    threads: usize,
    search: impl Fn() -> Result<Outcome> + Sync + Send,
) -> Result<(Vec<Outcome>, f64, Memory)> {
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
    let snapshot = memory()?;
    Ok((black_box(results), elapsed, snapshot))
}

fn validate_nodes(scenario: &Scenario, nodes: impl Iterator<Item = usize>) -> Result<Digest> {
    let mut seen = vec![false; scenario.n];
    let mut digest = Digest::new();
    for node in nodes {
        ensure!(
            node < scenario.reachable() && !seen[node],
            "invalid or repeated traversal node {node}"
        );
        seen[node] = true;
        digest.push(node);
    }
    ensure!(
        digest.count == scenario.reachable(),
        "wrong traversal node count"
    );
    Ok(digest)
}

fn validate_path(
    scenario: &Scenario,
    path: Option<Vec<usize>>,
    expected: Option<usize>,
) -> Result<Digest> {
    let mut digest = Digest::new();
    match (path, expected) {
        (Some(path), Some(_)) => {
            scenario.validate_path(&path, expected)?;
            for node in path {
                digest.push(node);
            }
        }
        (None, None) => {}
        _ => anyhow::bail!("wrong shortest-path reachability"),
    }
    Ok(digest)
}

fn validate_stateful(
    scenario: &Scenario,
    result: &Outcome,
    pet: Option<&DiGraph<(), ()>>,
) -> Result<Digest> {
    let mut digest = Digest::new();
    let mut add = |nodes: &[usize],
                   edges: &[usize],
                   state: u64,
                   reverse_ids: bool,
                   endpoints: &mut dyn FnMut(usize) -> Option<(usize, usize)>|
     -> Result<()> {
        stateful_fixture::validate(nodes, edges, state, endpoints)?;
        let mut path = Digest::new();
        for &node in nodes {
            path.push(node);
        }
        for &edge in edges {
            path.push(if reverse_ids {
                scenario.edges.len() - 1 - edge
            } else {
                edge
            });
        }
        path.push(state as usize);
        digest.push((path.a ^ path.b.rotate_left(17)) as usize);
        Ok(())
    };
    match result {
        Outcome::RxState(paths) => {
            for path in paths {
                let nodes: Vec<_> = path.nodes.iter().map(|n| n.0).collect();
                let edges: Vec<_> = path.edges.iter().map(|e| e.0).collect();
                add(&nodes, &edges, path.state, false, &mut |id| {
                    scenario
                        .edges
                        .get(id)
                        .map(|&(u, v)| (u as usize, v as usize))
                })?;
            }
        }
        Outcome::PetState(paths) => {
            let graph = pet.context("missing petgraph")?;
            for path in paths {
                add(&path.nodes, &path.edges, path.state, true, &mut |id| {
                    stateful_fixture::pet_endpoints(graph, id)
                })?;
            }
        }
        _ => anyhow::bail!("wrong stateful result"),
    }
    ensure!(digest.count > 0, "stateful scenario produced no paths");
    Ok(digest)
}

fn digest_outcome(
    scenario: &Scenario,
    result: &Outcome,
    expected: Option<usize>,
    pet: Option<&DiGraph<(), ()>>,
) -> Result<Digest> {
    match result {
        Outcome::RxNodes(nodes) => validate_nodes(scenario, nodes.iter().map(|n| n.0)),
        Outcome::PetNodes(nodes) => validate_nodes(scenario, nodes.iter().copied()),
        Outcome::RxPath(path) => validate_path(
            scenario,
            path.as_ref().map(|p| p.iter().map(|n| n.0).collect()),
            expected,
        ),
        Outcome::PetPath(path) => validate_path(scenario, path.clone(), expected),
        _ => validate_stateful(scenario, result, pet),
    }
}

fn validate_outcomes(
    scenario: &Scenario,
    outcomes: &[Outcome],
    pet: Option<&DiGraph<(), ()>>,
) -> Result<Vec<Digest>> {
    let expected = if scenario.operation == "shortest" {
        scenario.shortest_len()
    } else {
        None
    };
    let digests: Vec<_> = outcomes
        .iter()
        .map(|o| digest_outcome(scenario, o, expected, pet))
        .collect::<Result<_>>()?;
    ensure!(
        digests.windows(2).all(|d| d[0] == d[1]),
        "concurrent outputs differ"
    );
    Ok(digests)
}

fn validate_rx_edges(graph: &rxgraph::ColumnarGraph, scenario: &Scenario) -> Result<()> {
    let mut seen = vec![false; scenario.edges.len()];
    for edge in graph.edges() {
        let edge = edge?;
        let id = edge.id.0;
        ensure!(id < seen.len() && !seen[id], "invalid edge id");
        seen[id] = true;
        ensure!(
            scenario.edges[id] == (edge.source.0 as u32, edge.destination.0 as u32),
            "rxgraph edge differs"
        );
    }
    ensure!(seen.iter().all(|v| *v), "missing edge");
    Ok(())
}
fn validate_pet_edges(graph: &DiGraph<(), ()>, scenario: &Scenario) -> Result<()> {
    let reverse = matches!(
        scenario.operation.as_str(),
        "bfs" | "shortest" | "stateful" | "stateful_dfs"
    );
    for (index, edge) in graph.edge_references().enumerate() {
        let input = if reverse {
            scenario.edges.len() - 1 - index
        } else {
            index
        };
        ensure!(
            scenario.edges[input] == (edge.source().index() as u32, edge.target().index() as u32),
            "petgraph edge differs"
        );
    }
    ensure!(graph.edge_count() == scenario.edges.len(), "missing edge");
    Ok(())
}

fn main() -> Result<()> {
    let library = env::var("RXGRAPH_MEMORY_LIBRARY")?;
    let scenario = Scenario::from_env()?;
    let n = scenario.n;
    let operation = scenario.operation.as_str();
    let low_memory = env::var("RXGRAPH_BENCH_LOW_MEMORY").as_deref() == Ok("1");
    let threads: usize = env::var("RXGRAPH_BENCH_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    ensure!(
        threads > 0 && (threads == 1 || operation != "build"),
        "invalid thread count"
    );
    if threads > 1 {
        ensure!(
            rayon::current_num_threads() == threads,
            "Rayon thread count differs"
        );
    }
    let input_memory = memory()?;
    let start = Instant::now();
    let (build, prep, ready_memory, outcomes, elapsed, measured_memory, prep_digest) =
        if library == "rxgraph" {
            let graph = Graph::from_parts_with_options(
                std::iter::repeat_n((), n),
                scenario
                    .edges
                    .iter()
                    .map(|&(u, v)| (u as usize, v as usize)),
                BuildOptions { low_memory },
            )?;
            let build = start.elapsed().as_secs_f64();
            ensure!(
                graph.node_count() == n && graph.edge_count() == scenario.edges.len(),
                "wrong graph size"
            );
            let mut prep_digest = Digest::new();
            let prep_start = Instant::now();
            if scenario.incoming {
                for node in graph.ancestors_many(&[0_usize])? {
                    prep_digest.unordered(node.0 as u64);
                }
            }
            let prep = if scenario.incoming {
                prep_start.elapsed().as_secs_f64()
            } else {
                0.0
            };
            let ready_memory = memory()?;
            let (outcomes, elapsed, measured_memory) = if operation == "build" {
                (vec![], 0.0, ready_memory)
            } else {
                batch(threads, || {
                    Ok(match operation {
                        "bfs" => Outcome::RxNodes(graph.bfs(0_usize, None)?),
                        "dfs" => Outcome::RxNodes(graph.dfs(0_usize, None)?),
                        "shortest" => Outcome::RxPath(graph.shortest_path(0_usize, n - 1)?),
                        "stateful" | "stateful_dfs" => Outcome::RxState(stateful_batch(|| {
                            stateful_fixture::rxgraph(&graph, stateful_strategy(operation))
                        })?),
                        _ => unreachable!(),
                    })
                })?
            };
            let digests = validate_outcomes(&scenario, &outcomes, None)?;
            if operation == "build" || env::var_os("RXGRAPH_BENCH_FULL_CHECK").is_some() {
                validate_rx_edges(&graph, &scenario)?;
            }
            (
                build,
                prep,
                ready_memory,
                digests,
                elapsed,
                measured_memory,
                prep_digest,
            )
        } else if library == "petgraph" {
            let mut graph = DiGraph::<(), ()>::with_capacity(n, scenario.edges.len());
            for _ in 0..n {
                graph.add_node(());
            }
            if matches!(operation, "bfs" | "shortest" | "stateful" | "stateful_dfs") {
                for &(u, v) in scenario.edges.iter().rev() {
                    graph.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), ());
                }
            } else {
                for &(u, v) in &scenario.edges {
                    graph.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), ());
                }
            }
            let build = start.elapsed().as_secs_f64();
            ensure!(
                graph.node_count() == n && graph.edge_count() == scenario.edges.len(),
                "wrong graph size"
            );
            let mut prep_digest = Digest::new();
            let prep_start = Instant::now();
            if scenario.incoming {
                for node in petgraph_incoming(&graph) {
                    prep_digest.unordered(node as u64);
                }
            }
            let prep = if scenario.incoming {
                prep_start.elapsed().as_secs_f64()
            } else {
                0.0
            };
            let ready_memory = memory()?;
            let (outcomes, elapsed, measured_memory) = if operation == "build" {
                (vec![], 0.0, ready_memory)
            } else {
                batch(threads, || {
                    Ok(match operation {
                        "bfs" => {
                            let mut walk = Bfs::new(&graph, NodeIndex::new(0));
                            let mut out = Vec::new();
                            while let Some(x) = walk.next(&graph) {
                                out.push(x.index());
                            }
                            Outcome::PetNodes(out)
                        }
                        "dfs" => {
                            let mut walk = Dfs::new(&graph, NodeIndex::new(0));
                            let mut out = Vec::new();
                            while let Some(x) = walk.next(&graph) {
                                out.push(x.index());
                            }
                            Outcome::PetNodes(out)
                        }
                        "shortest" => Outcome::PetPath(petgraph_shortest_path(&graph, n)),
                        "stateful" | "stateful_dfs" => Outcome::PetState(stateful_batch(|| {
                            Ok(stateful_fixture::petgraph(
                                &graph,
                                stateful_strategy(operation),
                            ))
                        })?),
                        _ => unreachable!(),
                    })
                })?
            };
            let digests = validate_outcomes(&scenario, &outcomes, Some(&graph))?;
            if operation == "build" || env::var_os("RXGRAPH_BENCH_FULL_CHECK").is_some() {
                validate_pet_edges(&graph, &scenario)?;
            }
            (
                build,
                prep,
                ready_memory,
                digests,
                elapsed,
                measured_memory,
                prep_digest,
            )
        } else {
            anyhow::bail!("unknown library {library}");
        };
    black_box(&scenario.edges);
    let mut digest = outcomes.first().copied().unwrap_or_else(Digest::new);
    if operation == "build" {
        digest.count = n;
    }
    println!(
        "{}",
        serde_json::json!({"library":library,"operation":operation,"shape":scenario.shape,"order":scenario.order,"seed":scenario.seed,"incoming":scenario.incoming,"nodes":n,"edges":scenario.edges.len(),"build_seconds":build,"prepare_seconds":prep,"search_seconds":elapsed,"result_count":digest.count,"digest":digest.text(),"incoming_digest":prep_digest.text(),"input_rss_bytes":input_memory.rss,"graph_rss_delta_bytes":ready_memory.rss as i128-input_memory.rss as i128,"peak_rss_bytes":measured_memory.peak,"measured_rss_bytes":measured_memory.rss})
    );
    Ok(())
}
