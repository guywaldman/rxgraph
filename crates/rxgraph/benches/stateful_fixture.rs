use anyhow::{Result, ensure};
use petgraph::{
    graph::{DiGraph, EdgeIndex, NodeIndex},
    visit::EdgeRef,
};
use rxgraph::{
    GraphPath, GraphStorage as Graph, NodeId, SearchOptions, Transition, TraversalStrategy,
    plugin::{ColumnarEdgeCtx, ColumnarKernel},
};
use std::collections::VecDeque;

const DEPTH: usize = 6;
const BUDGET: u64 = 22;

#[derive(Clone)]
struct BudgetKernel;

pub fn next_state(src: usize, dest: usize, state: u64) -> Option<u64> {
    let next = state + 1 + ((src as u64 * 31 + dest as u64 * 17) % 5);
    (next <= BUDGET && (dest as u64 ^ next) % 13 != 0).then_some(next)
}

impl ColumnarKernel for BudgetKernel {
    type State = u64;
    fn initial_state(&self, _: &Graph, _: NodeId) -> Result<u64, rxgraph::GraphError> {
        Ok(0)
    }
    fn transition(
        &self,
        cx: &ColumnarEdgeCtx<'_, u64>,
    ) -> Result<Transition<u64>, rxgraph::GraphError> {
        let Some(next) = next_state(cx.src_id().0, cx.dest_id().0, *cx.state()) else {
            return Ok(Transition::Reject);
        };
        Ok(if cx.depth() == DEPTH {
            Transition::Complete(next)
        } else {
            Transition::Continue(next)
        })
    }
}

pub fn rxgraph(g: &Graph, strategy: TraversalStrategy) -> Result<Vec<GraphPath<u64>>> {
    Ok(g.search(
        BudgetKernel,
        SearchOptions {
            start_nodes: vec![NodeId(0)],
            max_depth: Some(DEPTH),
            strategy,
            parallel: false,
            ..SearchOptions::default()
        },
    )?
    .paths)
}

pub struct Path {
    pub nodes: Vec<usize>,
    pub edges: Vec<usize>,
    pub state: u64,
}

pub fn petgraph(g: &DiGraph<(), ()>, strategy: TraversalStrategy) -> Vec<Path> {
    if matches!(strategy, TraversalStrategy::DepthFirst) {
        return petgraph_dfs(g);
    }
    struct Entry {
        node: usize,
        edge: Option<usize>,
        parent: Option<usize>,
        depth: usize,
        state: u64,
        owners: usize,
    }
    let mut arena = vec![Entry {
        node: 0,
        edge: None,
        parent: None,
        depth: 0,
        state: 0,
        owners: 1,
    }];
    let mut free: Option<usize> = None;
    let mut frontier = VecDeque::from([0_usize]);
    let mut results = Vec::new();
    while let Some(index) = frontier.pop_front() {
        let src = arena[index].node;
        for edge in g.edges(NodeIndex::new(src)) {
            let dest = edge.target().index();
            let mut parent = Some(index);
            let mut revisited = false;
            while let Some(i) = parent {
                if arena[i].node == dest {
                    revisited = true;
                    break;
                }
                parent = arena[i].parent;
            }
            if revisited {
                continue;
            }
            let Some(state) = next_state(src, dest, arena[index].state) else {
                continue;
            };
            let depth = arena[index].depth + 1;
            if depth == DEPTH {
                let mut nodes = Vec::with_capacity(DEPTH + 1);
                nodes.push(dest);
                let mut edges = Vec::with_capacity(DEPTH);
                edges.push(edge.id().index());
                let mut parent = Some(index);
                while let Some(i) = parent {
                    nodes.push(arena[i].node);
                    if let Some(edge) = arena[i].edge {
                        edges.push(edge);
                    }
                    parent = arena[i].parent;
                }
                nodes.reverse();
                edges.reverse();
                results.push(Path {
                    nodes,
                    edges,
                    state,
                });
            } else {
                arena[index].owners += 1;
                let entry = Entry {
                    node: dest,
                    edge: Some(edge.id().index()),
                    parent: Some(index),
                    depth,
                    state,
                    owners: 1,
                };
                let child = if let Some(slot) = free {
                    free = arena[slot].parent;
                    arena[slot] = entry;
                    slot
                } else {
                    let slot = arena.len();
                    arena.push(entry);
                    slot
                };
                frontier.push_back(child);
            }
        }
        let mut release = Some(index);
        while let Some(slot) = release {
            arena[slot].owners -= 1;
            if arena[slot].owners != 0 {
                break;
            }
            release = std::mem::replace(&mut arena[slot].parent, free);
            free = Some(slot);
        }
    }
    results
}

fn petgraph_dfs(g: &DiGraph<(), ()>) -> Vec<Path> {
    fn visit(
        g: &DiGraph<(), ()>,
        nodes: &mut Vec<usize>,
        edges: &mut Vec<usize>,
        state: u64,
        results: &mut Vec<Path>,
    ) {
        let src = *nodes.last().unwrap();
        for edge in g.edges(NodeIndex::new(src)) {
            let dest = edge.target().index();
            if nodes.contains(&dest) {
                continue;
            }
            let Some(next) = next_state(src, dest, state) else {
                continue;
            };
            nodes.push(dest);
            edges.push(edge.id().index());
            if edges.len() == DEPTH {
                results.push(Path {
                    nodes: nodes.clone(),
                    edges: edges.clone(),
                    state: next,
                });
            } else {
                visit(g, nodes, edges, next, results);
            }
            nodes.pop();
            edges.pop();
        }
    }
    let mut results = Vec::new();
    visit(g, &mut vec![0], &mut Vec::new(), 0, &mut results);
    results
}

pub fn validate(
    nodes: &[usize],
    edges: &[usize],
    state: u64,
    mut endpoints: impl FnMut(usize) -> Option<(usize, usize)>,
) -> Result<()> {
    ensure!(
        nodes.len() == DEPTH + 1 && edges.len() == DEPTH && nodes[0] == 0,
        "invalid stateful path length"
    );
    let mut expected = 0;
    for (index, &edge) in edges.iter().enumerate() {
        let (src, dest) = (nodes[index], nodes[index + 1]);
        ensure!(
            endpoints(edge) == Some((src, dest)),
            "stateful path edge does not match nodes"
        );
        ensure!(
            !nodes[..=index].contains(&dest),
            "stateful path revisits a node"
        );
        expected = next_state(src, dest, expected)
            .ok_or_else(|| anyhow::anyhow!("rejected stateful transition"))?;
    }
    ensure!(expected == state, "wrong stateful final state");
    Ok(())
}

pub fn pet_endpoints(g: &DiGraph<(), ()>, edge: usize) -> Option<(usize, usize)> {
    g.edge_endpoints(EdgeIndex::new(edge))
        .map(|(u, v)| (u.index(), v.index()))
}
