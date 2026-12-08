//! Example native traversal kernel for `rxgraph`.
//!
//! This crate implements [`rxgraph::plugin::TypedKernel`] and exposes it through a
//! generated Python extension module. The kernel is selectable with
//! `graph.search(kernel="hop_budget", params={...})`.
//!
//! The kernel implemented here is [`HopBudget`]: starting from a node, walk the
//! graph over native Rust payload structs. Node payloads contain a `profile`
//! struct (`target`); edge payloads contain a `policy` struct (`enabled`,
//! `hop_costs`). The kernel emits a path once it reaches a target node, or once
//! the hop budget is used.

use pyo3::{exceptions::PyRuntimeError, prelude::*};
use rxgraph::{
    ArrowRow, ArrowStruct, Transition, native,
    plugin::{PayloadField, TypedKernel},
};
use std::result::Result;

#[path = "../../../crates/rxgraph/examples/infinite_graph/grid.rs"]
mod grid;

/// Per-path state carried by [`HopBudget`].
///
/// Kept deliberately tiny and `Copy`; the engine clones state for every child
/// path, so cheap state keeps search fast.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct HopState {
    /// Number of edges accepted so far on this path.
    hops: u64,
}

/// Stop after `max_hops` weighted hops, or earlier at a target node.
///
/// `profile_col` names a node struct column with fields:
/// - `target: bool`
///
/// `policy_col` names an edge struct column with fields:
/// - `enabled: bool`
/// - `hop_costs: list[int]`
#[derive(Clone, Debug)]
pub struct HopBudget {
    /// Maximum number of edges any emitted path may contain.
    pub max_hops: u64,
    /// Name of the node struct column that marks targets.
    pub profile_col: String,
    /// Name of the edge struct column that controls edge acceptance/cost.
    pub policy_col: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HopNode {
    target: bool,
}

impl HopNode {
    fn is_goal(&self) -> bool {
        self.target
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NodeProfile {
    target: bool,
}

impl TryFrom<ArrowStruct<'_>> for NodeProfile {
    type Error = rxgraph::GraphError;

    fn try_from(row: ArrowStruct<'_>) -> Result<Self, Self::Error> {
        Ok(Self {
            target: row.bool("target")?.unwrap_or(false),
        })
    }
}

impl TryFrom<ArrowRow<'_>> for HopNode {
    type Error = rxgraph::GraphError;

    fn try_from(row: ArrowRow<'_>) -> Result<Self, Self::Error> {
        let profile = row.struct_as::<NodeProfile>("profile")?.unwrap_or_default();
        Ok(Self {
            target: profile.target,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HopEdge {
    enabled: bool,
    hop_costs: Vec<u64>,
}

impl HopEdge {
    fn cost(&self) -> u64 {
        self.hop_costs.iter().sum()
    }
}

impl TryFrom<ArrowRow<'_>> for HopEdge {
    type Error = rxgraph::GraphError;

    fn try_from(row: ArrowRow<'_>) -> Result<Self, Self::Error> {
        let policy = row
            .struct_("policy")?
            .ok_or_else(|| rxgraph::GraphError::message("edge policy struct is required"))?;
        Ok(Self {
            enabled: policy.bool("enabled")?.unwrap_or(false),
            hop_costs: read_u64_list(policy.list_items("hop_costs")?)?,
        })
    }
}

impl HopBudget {
    /// Builds a [`HopBudget`] from a JSON params object.
    ///
    /// Expected shape:
    /// `{ "max_hops": <u64>, "profile_col": "<column>", "policy_col": "<column>" }`.
    pub fn from_params(params: &serde_json::Value) -> Result<Self, rxgraph::GraphError> {
        let max_hops = params
            .get("max_hops")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| rxgraph::GraphError::message("param `max_hops` (u64) is required"))?;
        let profile_col = params
            .get("profile_col")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                rxgraph::GraphError::message("param `profile_col` (string) is required")
            })?
            .to_string();
        let policy_col = params
            .get("policy_col")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| rxgraph::GraphError::message("param `policy_col` (string) is required"))?
            .to_string();
        Ok(Self {
            max_hops,
            profile_col,
            policy_col,
        })
    }
}

impl TypedKernel for HopBudget {
    fn node_fields(&self) -> Vec<PayloadField> {
        vec![PayloadField::aliased(self.profile_col.clone(), "profile")]
    }

    fn edge_fields(&self) -> Vec<PayloadField> {
        vec![PayloadField::aliased(self.policy_col.clone(), "policy")]
    }
}

impl native::Kernel for HopBudget {
    type Node = HopNode;
    type Edge = HopEdge;
    type State = HopState;
    type Error = rxgraph::GraphError;
    fn initial_state(
        &self,
        _cx: &native::StartCtx<'_, Self::Node, Self::Edge>,
    ) -> Result<Self::State, Self::Error> {
        Ok(HopState::default())
    }

    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, Self::Node, Self::Edge, Self::State>,
    ) -> Result<Transition<Self::State>, Self::Error> {
        // `cx.state()` is the parent path's state. Edge policy is a native
        // struct decoded from Arrow before traversal calls into this kernel.
        let edge = cx.edge()?;
        let next_hops = cx.state().hops.saturating_add(edge.cost());
        if !edge.enabled || next_hops > self.max_hops {
            return Ok(Transition::Reject);
        }
        let state = HopState { hops: next_hops };
        // Emit the path if we reached the hop budget...
        if state.hops >= self.max_hops {
            return Ok(Transition::Complete(state));
        }
        // ...or if the destination node's `profile` marks it as a goal.
        Ok(if cx.dest()?.is_goal() {
            Transition::Complete(state)
        } else {
            Transition::Continue(state)
        })
    }
}

fn read_u64_list(items: Option<rxgraph::ArrowList>) -> Result<Vec<u64>, rxgraph::GraphError> {
    let Some(items) = items else {
        return Ok(Vec::new());
    };
    (0..items.len())
        .map(|index| {
            items.u64(index)?.ok_or_else(|| {
                rxgraph::GraphError::message(format!("hop_costs[{index}] cannot be null"))
            })
        })
        .collect()
}

rxgraph::plugin::inventory::submit! {
    rxgraph::plugin::TypedKernelEntry {
        name: "hop_budget",
        make: |params| Ok(rxgraph::plugin::boxed_typed_run(HopBudget::from_params(params)?)),
    }
}

/// Find a route through an implicit grid using a Python neighbor callback.
#[pyfunction]
#[pyo3(signature = (neighbors, start, goal, *, max_depth))]
fn find_implicit_path(
    neighbors: &Bound<'_, PyAny>,
    start: grid::Point,
    goal: grid::Point,
    max_depth: usize,
) -> PyResult<Option<Vec<grid::Point>>> {
    grid::find_path(start, goal, max_depth, |point| {
        neighbors
            .call1((point,))
            .and_then(|result| result.extract())
            .map_err(rxgraph::GraphError::new)
    })
    .map_err(|error| {
        error
            .downcast_ref::<PyErr>()
            .map(|error| error.clone_ref(neighbors.py()))
            .unwrap_or_else(|| PyRuntimeError::new_err(error.to_string()))
    })
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    rxgraph::plugin::register(m)?;
    m.add_function(wrap_pyfunction!(find_implicit_path, m)?)
}

#[cfg(test)]
mod tests {
    use rxgraph::plugin::TypedSource;
    use std::sync::Arc;

    use arrow::{
        array::{Array, ArrayRef, BooleanArray, ListArray, RecordBatch, UInt64Array, StructArray},
        datatypes::{DataType, Field, Int64Type, Schema},
    };
    use rxgraph::{ColumnarGraph, Graph, NodeId, SearchOptions};

    // Required graph identity columns: nodes need `id`; edges need `id`, `src`,
    // `dest`. (These names are part of the public data model.)
    /// a -> b -> c -> d, with `profile.target` true only at node `c`.
    fn line_graph() -> ColumnarGraph {
        let profile = StructArray::from(vec![(
            Arc::new(Field::new("target", DataType::Boolean, true)),
            Arc::new(BooleanArray::from(vec![
                Some(false),
                Some(false),
                Some(true),
                Some(false),
            ])) as ArrayRef,
        )]);
        let nodes = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::UInt64, false),
                Field::new("profile", profile.data_type().clone(), true),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![0, 1, 2, 3])),
                Arc::new(profile),
            ],
        )
        .unwrap();

        let hop_costs = ListArray::from_iter_primitive::<Int64Type, _, _>(vec![
            Some(vec![Some(1)]),
            Some(vec![Some(1), Some(1)]),
            Some(vec![Some(1)]),
        ]);
        let policy = StructArray::from(vec![
            (
                Arc::new(Field::new("enabled", DataType::Boolean, true)),
                Arc::new(BooleanArray::from(vec![Some(true), Some(true), Some(true)])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("hop_costs", hop_costs.data_type().clone(), true)),
                Arc::new(hop_costs) as ArrayRef,
            ),
        ]);
        let edges = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::UInt64, false),
                Field::new("src", DataType::UInt64, false),
                Field::new("dest", DataType::UInt64, false),
                Field::new("policy", policy.data_type().clone(), true),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![0, 1, 2])),
                Arc::new(UInt64Array::from(vec![0, 1, 2])),
                Arc::new(UInt64Array::from(vec![1, 2, 3])),
                Arc::new(policy),
            ],
        )
        .unwrap();

        Graph::from_arrow(nodes, edges).unwrap()
    }

    fn run(graph: &ColumnarGraph, params: serde_json::Value) -> rxgraph::plugin::OwnedSearchResult {
        // Resolve the kernel by name exactly like the Python selector does.
        let kernel = rxgraph::plugin::build_typed_kernel("hop_budget", &params).unwrap();
        kernel
            .run(
                graph,
                TypedSource::Arrow,
                SearchOptions {
                    start_nodes: vec![NodeId(0)],
                    parallel: false,
                    ..SearchOptions::default()
                },
            )
            .unwrap()
    }

    #[test]
    fn registered_under_its_name() {
        // build_typed_kernel succeeds => the macro registered the kernel by name.
        assert!(rxgraph::plugin::build_typed_kernel("hop_budget", &serde_json::json!({})).is_err());
        assert!(
            rxgraph::plugin::build_typed_kernel(
                "hop_budget",
                &serde_json::json!({
                    "max_hops": 3,
                    "profile_col": "profile",
                    "policy_col": "policy",
                })
            )
            .is_ok()
        );
    }

    #[test]
    fn stops_at_target_node_before_hop_budget() {
        let graph = line_graph();
        let result = run(
            &graph,
            serde_json::json!({
                "max_hops": 10,
                "profile_col": "profile",
                "policy_col": "policy",
            }),
        );

        // First emitted path ends at target node `c` after weighted hop cost 3.
        assert_eq!(result.paths.len(), 1);
        let path = &result.paths[0];
        assert_eq!(path.nodes, vec![NodeId(0), NodeId(1), NodeId(2)]);
        assert_eq!(path.edges, vec![NodeId(0), NodeId(1)]);
        assert_eq!(
            path.state,
            vec![("hops".to_string(), rxgraph::Value::U64(3))]
        );
    }

    #[test]
    fn stops_at_hop_budget_when_no_target_reached() {
        let graph = line_graph();
        // Budget of 1 hop is exhausted at node `b`, before reaching target `c`.
        let result = run(
            &graph,
            serde_json::json!({
                "max_hops": 1,
                "profile_col": "profile",
                "policy_col": "policy",
            }),
        );

        assert_eq!(result.paths.len(), 1);
        let path = &result.paths[0];
        assert_eq!(path.nodes, vec![NodeId(0), NodeId(1)]);
        assert_eq!(path.edges, vec![NodeId(0)]);
        assert_eq!(
            path.state,
            vec![("hops".to_string(), rxgraph::Value::U64(1))]
        );
    }
}
