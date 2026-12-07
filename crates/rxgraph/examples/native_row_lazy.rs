use std::result::Result;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    sync::OnceLock,
};

use anyhow::{Context, Result as AnyResult};
use rxgraph::{
    GraphId, NodeIndex, SearchOptions, Transition, TraversalStrategy,
    native::{self, GraphStore, OutgoingEdge},
};

fn main() -> AnyResult<()> {
    let store = FraudStore::sample();
    let result = run_search(&store, false)?;

    println!(
        "paths={} evaluated_edges={} loaded_nodes={:?} loaded_edges={:?} loaded_outgoing={:?}",
        result.paths.len(),
        result.stats.evaluated_edges,
        store.loaded_nodes(),
        store.loaded_edges(),
        store.loaded_outgoing(),
    );
    for path in result.paths {
        let labels = path
            .nodes
            .iter()
            .map(|node| node.payload.label)
            .collect::<Vec<_>>();
        println!(
            "path labels={labels:?} risk={} checkpoints={:?}",
            path.state.total_risk, path.state.checkpoints
        );
    }

    Ok(())
}

fn run_search(
    store: &FraudStore,
    intermediate_states: bool,
) -> AnyResult<native::SearchResult<'_, Account, Transfer, RiskState>> {
    Ok(native::search(
        store,
        RiskKernel {
            max_risk: 7,
            require_checkpoint: true,
        },
        SearchOptions {
            start_nodes: vec![0_u64.into()],
            strategy: TraversalStrategy::BreadthFirst,
            intermediate_states,
            ..SearchOptions::default()
        },
    )?)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Account {
    label: &'static str,
    target: bool,
    blocked: bool,
    checkpoint: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Transfer {
    risk: u64,
    allowed: bool,
}

#[derive(Clone, Debug)]
struct TransferRow {
    src: NodeIndex,
    dest: NodeIndex,
    transfer: Transfer,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RiskState {
    total_risk: u64,
    visited: BTreeSet<NodeIndex>,
    checkpoints: BTreeMap<NodeIndex, &'static str>,
}

#[derive(Clone, Debug)]
struct RiskKernel {
    max_risk: u64,
    require_checkpoint: bool,
}

impl native::Kernel for RiskKernel {
    type Node = Account;
    type Edge = Transfer;
    type State = RiskState;
    type Error = rxgraph::GraphError;

    fn initial_state(
        &self,
        cx: &native::StartCtx<'_, Self::Node, Self::Edge>,
    ) -> Result<Self::State, Self::Error> {
        let account = cx.node()?;
        let mut visited = BTreeSet::new();
        visited.insert(cx.index());
        let mut checkpoints = BTreeMap::new();
        if account.checkpoint {
            checkpoints.insert(cx.index(), account.label);
        }
        Ok(RiskState {
            total_risk: 0,
            visited,
            checkpoints,
        })
    }

    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, Self::Node, Self::Edge, Self::State>,
    ) -> Result<Transition<Self::State>, Self::Error> {
        let transfer = cx.edge()?;
        let dest = cx.dest()?;
        if !(transfer.allowed
            && !dest.blocked
            && cx.state().total_risk.saturating_add(transfer.risk) <= self.max_risk)
        {
            return Ok(Transition::Reject);
        }
        let mut next = cx.state().clone();
        next.total_risk += transfer.risk;
        next.visited.insert(cx.dest_index());
        if dest.checkpoint {
            next.checkpoints.insert(cx.dest_index(), dest.label);
        }
        Ok(
            if dest.target && (!self.require_checkpoint || !next.checkpoints.is_empty()) {
                Transition::Complete(next)
            } else {
                Transition::Continue(next)
            },
        )
    }
}

struct FraudStore {
    accounts: Vec<Account>,
    transfers: Vec<TransferRow>,
    outgoing_index: Vec<Vec<usize>>,
    account_cache: Vec<OnceLock<Account>>,
    transfer_cache: Vec<OnceLock<Transfer>>,
    outgoing_cache: Vec<OnceLock<Vec<OutgoingEdge>>>,
    account_loads: RefCell<BTreeSet<NodeIndex>>,
    transfer_loads: RefCell<BTreeSet<u32>>,
    outgoing_loads: RefCell<BTreeSet<NodeIndex>>,
}

impl FraudStore {
    fn sample() -> Self {
        let accounts = vec![
            Account {
                label: "origin",
                target: false,
                blocked: false,
                checkpoint: false,
            },
            Account {
                label: "merchant",
                target: false,
                blocked: false,
                checkpoint: true,
            },
            Account {
                label: "sink",
                target: true,
                blocked: false,
                checkpoint: false,
            },
            Account {
                label: "cold-wallet",
                target: false,
                blocked: false,
                checkpoint: false,
            },
            Account {
                label: "blocked",
                target: true,
                blocked: true,
                checkpoint: false,
            },
        ];
        let transfers = vec![
            TransferRow {
                src: rxgraph::NodeIndex(0),
                dest: rxgraph::NodeIndex(1),
                transfer: Transfer {
                    risk: 2,
                    allowed: true,
                },
            },
            TransferRow {
                src: rxgraph::NodeIndex(1),
                dest: rxgraph::NodeIndex(2),
                transfer: Transfer {
                    risk: 4,
                    allowed: true,
                },
            },
            TransferRow {
                src: rxgraph::NodeIndex(1),
                dest: rxgraph::NodeIndex(4),
                transfer: Transfer {
                    risk: 1,
                    allowed: true,
                },
            },
            TransferRow {
                src: rxgraph::NodeIndex(3),
                dest: rxgraph::NodeIndex(2),
                transfer: Transfer {
                    risk: 1,
                    allowed: true,
                },
            },
        ];
        Self::new(accounts, transfers)
    }

    fn new(accounts: Vec<Account>, transfers: Vec<TransferRow>) -> Self {
        let mut outgoing_index = vec![Vec::new(); accounts.len()];
        for (edge, transfer) in transfers.iter().enumerate() {
            outgoing_index[usize::from(transfer.src)].push(edge);
        }
        let account_cache = (0..accounts.len()).map(|_| OnceLock::new()).collect();
        let transfer_cache = (0..transfers.len()).map(|_| OnceLock::new()).collect();
        let outgoing_cache = (0..accounts.len()).map(|_| OnceLock::new()).collect();
        Self {
            accounts,
            transfers,
            outgoing_index,
            account_cache,
            transfer_cache,
            outgoing_cache,
            account_loads: RefCell::new(BTreeSet::new()),
            transfer_loads: RefCell::new(BTreeSet::new()),
            outgoing_loads: RefCell::new(BTreeSet::new()),
        }
    }

    fn loaded_nodes(&self) -> BTreeSet<NodeIndex> {
        self.account_loads.borrow().clone()
    }

    fn loaded_edges(&self) -> BTreeSet<u32> {
        self.transfer_loads.borrow().clone()
    }

    fn loaded_outgoing(&self) -> BTreeSet<NodeIndex> {
        self.outgoing_loads.borrow().clone()
    }
}

impl GraphStore for FraudStore {
    type Node = Account;
    type Edge = Transfer;

    fn node_index(&self, external: GraphId<'_>) -> Result<Option<NodeIndex>, rxgraph::GraphError> {
        Ok(match external {
            GraphId::U64(value) if (value as usize) < self.accounts.len() => {
                Some(rxgraph::NodeIndex(value as u32))
            }
            _ => None,
        })
    }

    fn external_node(
        &self,
        internal: NodeIndex,
    ) -> Result<Option<GraphId<'_>>, rxgraph::GraphError> {
        Ok(((usize::from(internal)) < self.accounts.len())
            .then_some(GraphId::U64(u64::from(internal))))
    }

    fn external_edge(
        &self,
        internal: rxgraph::EdgeIndex,
    ) -> Result<Option<GraphId<'_>>, rxgraph::GraphError> {
        Ok(((usize::from(internal)) < self.transfers.len())
            .then_some(GraphId::U64(u64::from(internal))))
    }

    fn outgoing(&self, src: NodeIndex) -> Result<&[OutgoingEdge], rxgraph::GraphError> {
        let src_index = usize::from(src);
        let edge_ids = self
            .outgoing_index
            .get(src_index)
            .with_context(|| format!("node row {src} is out of range"))?;
        let outgoing = self
            .outgoing_cache
            .get(src_index)
            .context("outgoing cache row is missing")?
            .get_or_init(|| {
                self.outgoing_loads.borrow_mut().insert(src);
                edge_ids
                    .iter()
                    .map(|&edge| OutgoingEdge {
                        edge: rxgraph::EdgeIndex(edge as u32),
                        dest: self.transfers[edge].dest,
                    })
                    .collect()
            });
        Ok(outgoing)
    }

    fn node(&self, id: NodeIndex) -> Result<&Self::Node, rxgraph::GraphError> {
        let index = usize::from(id);
        let account = self
            .accounts
            .get(index)
            .with_context(|| format!("node row {id} is out of range"))?;
        Ok(self
            .account_cache
            .get(index)
            .context("account cache row is missing")?
            .get_or_init(|| {
                self.account_loads.borrow_mut().insert(id);
                account.clone()
            }))
    }

    fn edge(&self, id: rxgraph::EdgeIndex) -> Result<&Self::Edge, rxgraph::GraphError> {
        let index = usize::from(id);
        let transfer = self
            .transfers
            .get(index)
            .with_context(|| format!("edge row {id} is out of range"))?;
        Ok(self
            .transfer_cache
            .get(index)
            .context("transfer cache row is missing")?
            .get_or_init(|| {
                self.transfer_loads.borrow_mut().insert(id.0);
                transfer.transfer.clone()
            }))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn native_example_returns_native_state_and_payloads() {
        let store = FraudStore::sample();
        let result = run_search(&store, true).unwrap();

        assert_eq!(result.paths.len(), 1);
        let path = &result.paths[0];
        assert_eq!(
            path.nodes
                .iter()
                .map(|node| node.payload.label)
                .collect::<Vec<_>>(),
            vec!["origin", "merchant", "sink"]
        );
        assert_eq!(path.state.total_risk, 6);
        assert_eq!(path.state.visited, BTreeSet::from([0, 1, 2]));
        assert_eq!(path.state.checkpoints, BTreeMap::from([(1, "merchant")]));
        assert_eq!(
            path.nodes
                .iter()
                .map(|node| node.state.as_ref().unwrap().total_risk)
                .collect::<Vec<_>>(),
            vec![0, 2, 6]
        );
    }

    #[test]
    fn native_example_loads_only_reached_rows() {
        let store = FraudStore::sample();
        let result = run_search(&store, false).unwrap();

        assert_eq!(result.stats.evaluated_edges, 3);
        assert_eq!(store.loaded_outgoing(), BTreeSet::from([0, 1]));
        assert_eq!(store.loaded_nodes(), BTreeSet::from([0, 1, 2, 4]));
        assert_eq!(store.loaded_edges(), BTreeSet::from([0, 1, 2]));
    }
}
