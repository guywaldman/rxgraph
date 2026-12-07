//! Benchmark-only kernels: compare Arrow access, typed access and compound state.
use anyhow::{Context, Result as AnyResult};
use pyo3::prelude::*;
use rxgraph::plugin::ColumnarEdgeCtx as EdgeCtx;
use rxgraph::plugin::{ColumnarKernel as Kernel, ColumnarTargetCtx as TargetCtx, MemoizableKernel};
use rxgraph::{
    native,
    plugin::{BoxedRun, PayloadField, RunKernel, TypedKernel},
    *,
};
use std::borrow::Cow;
use std::result::Result;
use std::sync::atomic::{AtomicUsize, Ordering};

static EXACT_TRANSITIONS: AtomicUsize = AtomicUsize::new(0);

#[pyfunction]
fn reset_exact_transitions() {
    EXACT_TRANSITIONS.store(0, Ordering::Relaxed);
}
#[pyfunction]
fn exact_transitions() -> usize {
    EXACT_TRANSITIONS.load(Ordering::Relaxed)
}

#[derive(Clone, serde::Serialize)]
struct Details {
    label: String,
    values: Vec<u64>,
}
#[derive(Clone, serde::Serialize)]
struct State {
    spent: u64,
    details: Details,
}
#[derive(Clone)]
struct Budget {
    budget: u64,
    target: GraphId<'static>,
    large: bool,
}
impl Budget {
    fn from_params(p: &serde_json::Value) -> AnyResult<Self> {
        Ok(Self {
            budget: p["budget"].as_u64().context("budget")?,
            target: if let Some(value) = p["target"].as_u64() {
                value.into()
            } else if let Some(value) = p["target"].as_str() {
                value.to_owned().into()
            } else {
                anyhow::bail!("target must be a string or unsigned integer")
            },
            large: p["large"].as_bool().unwrap_or(false),
        })
    }
    fn initial(&self) -> State {
        State {
            spent: 0,
            details: Details {
                label: "native".into(),
                values: if self.large { vec![7; 256] } else { vec![] },
            },
        }
    }
    fn step(&self, old: &State, cost: u64, target: Option<GraphId<'_>>) -> Transition<State> {
        let spent = old.spent + cost;
        if spent > self.budget {
            return Transition::Reject;
        }
        let mut state = old.clone();
        state.spent = spent;
        if target == Some(self.target.as_ref()) {
            Transition::Complete(state)
        } else {
            Transition::Continue(state)
        }
    }
}
impl Kernel for Budget {
    type State = State;
    fn initial_state(&self, _: &Graph, _: NodeIndex) -> Result<State, rxgraph::GraphError> {
        Ok(self.initial())
    }
    fn transition(
        &self,
        cx: &EdgeCtx<'_, State>,
    ) -> Result<Transition<State>, rxgraph::GraphError> {
        EXACT_TRANSITIONS.fetch_add(1, Ordering::Relaxed);
        Ok(self.step(cx.state(), cx.edge_u64("cost")?.unwrap(), cx.dest_id()))
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &TargetCtx<'_, State>,
    ) -> Result<Option<Cow<'a, [NodeIndex]>>, rxgraph::GraphError> {
        let graph = match cx {
            TargetCtx::Start { graph, .. } => graph,
            TargetCtx::Edge { edge, .. } => edge.graph(),
        };
        let target = graph
            .node_index(self.target.clone())
            .context("target node")?;
        Ok(Some(Cow::Owned(vec![target])))
    }
}
impl MemoizableKernel for Budget {
    type Key = u64;
    fn state_key(&self, state: &State) -> u64 {
        state.spent
    }
}
#[derive(Clone)]
struct Cost(u64);
impl TryFrom<ArrowRow<'_>> for Cost {
    type Error = rxgraph::GraphError;
    fn try_from(row: ArrowRow<'_>) -> Result<Self, Self::Error> {
        Ok(Self(row.u64("cost")?.context("cost")?))
    }
}
impl TypedKernel for Budget {
    fn edge_fields(&self) -> Vec<PayloadField> {
        vec![PayloadField::new("cost")]
    }
}

impl native::Kernel for Budget {
    type Node = ();
    type Edge = Cost;
    type State = State;
    type Error = rxgraph::GraphError;
    fn initial_state(&self, _: &native::StartCtx<'_, (), Cost>) -> Result<State, Self::Error> {
        Ok(self.initial())
    }
    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, (), Cost, State>,
    ) -> Result<Transition<State>, Self::Error> {
        Ok(self.step(cx.state(), cx.edge()?.0, cx.dest_id()?))
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &native::TargetCtx<'a, (), Cost, State>,
    ) -> Result<Option<Cow<'a, [NodeIndex]>>, Self::Error> {
        let target = match cx {
            native::TargetCtx::Start { start, .. } => start.node_index(self.target.as_ref())?,
            native::TargetCtx::Edge { edge, .. } => edge.node_index(self.target.as_ref())?,
        }
        .context("target node")?;
        Ok(Some(Cow::Owned(vec![target])))
    }
}
// Exercise yielding and completed paths through the Python plugin boundary.
#[derive(Clone)]
struct Yielding(Budget);
impl Kernel for Yielding {
    type State = State;
    fn initial_state(&self, _: &Graph, _: NodeIndex) -> Result<State, rxgraph::GraphError> {
        Ok(self.0.initial())
    }
    fn transition(
        &self,
        cx: &EdgeCtx<'_, State>,
    ) -> Result<Transition<State>, rxgraph::GraphError> {
        let mut state = cx.state().clone();
        state.spent += 1;
        Ok(if cx.dest_id() == Some(self.0.target.as_ref()) {
            Transition::Complete(state)
        } else {
            Transition::Yield(state)
        })
    }
}
rxgraph::plugin::inventory::submit! {rxgraph::plugin::KernelEntry {name:"bench_yield",make:|p|Ok(rxgraph::plugin::boxed_run(Yielding(Budget::from_params(p)?)))}}
rxgraph::plugin::inventory::submit! {rxgraph::plugin::KernelEntry {name:"bench_arrow",make:|p|Ok(rxgraph::plugin::boxed_run(Budget::from_params(p)?))}}
rxgraph::plugin::inventory::submit! {rxgraph::plugin::KernelEntry {name:"bench_memo",make:|p|Ok(rxgraph::plugin::boxed_memoizable_run(Budget::from_params(p)?))}}
rxgraph::plugin::inventory::submit! {rxgraph::plugin::TypedKernelEntry {name:"bench_typed",make:|p|Ok(rxgraph::plugin::boxed_typed_run(Budget::from_params(p)?))}}
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    rxgraph::plugin::register(m)?;
    m.add_function(wrap_pyfunction!(reset_exact_transitions, m)?)?;
    m.add_function(wrap_pyfunction!(exact_transitions, m)?)?;
    Ok(())
}

struct LegacyRunner(BoxedRun);
impl RunKernel for LegacyRunner {
    fn run<'g>(
        &self,
        graph: &'g Graph,
        run: SearchOptions,
    ) -> Result<SearchResult<'g>, rxgraph::GraphError> {
        self.0.run(graph, run)
    }
}
rxgraph::plugin::inventory::submit! {rxgraph::plugin::KernelEntry {name:"bench_legacy",make:|p|Ok(Box::new(LegacyRunner(rxgraph::plugin::boxed_run(Budget::from_params(p)?))))}}
