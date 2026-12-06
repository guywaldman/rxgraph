//! Kernel adapters, search options, and traversal results.

use std::result::Result;

mod algo;
mod config;
mod engine;
mod kernel;
mod lazy;
mod memo;
pub mod native;
mod ownership;
mod progress;
mod registry;
mod state_encoder;
mod stream;
mod targets;
mod timeout;
mod typed;

use crate::{dsl::StateRow, graph::GraphId};

pub use algo::SearchKernel;
pub use config::{SearchOptions, TraversalStrategy};
pub(crate) use engine::Candidate;
pub use kernel::{EdgeCtx, EdgeField, FieldValue, Kernel, NodeField};
pub use memo::{MemoOptions, MemoizableKernel, MemoizedGraphSearchStream, MemoizedKernel};
pub use registry::{
    BoxedRun, BoxedTypedRun, KernelEntry, RunKernel, RunTypedKernel, TypedKernelEntry, TypedSource,
    boxed_memoizable_run, boxed_run, boxed_typed_run, build_kernel, build_typed_kernel, inventory,
};
#[cfg(feature = "python")]
pub(crate) use registry::{try_build_kernel, try_build_typed_kernel};
pub(crate) use stream::NativeSearchStream;
pub use stream::{GraphSearchStream, NativeBatchStream};
pub use targets::{Evaluation, TargetCtx, TargetOptions};
pub use timeout::SearchTimeout;
pub use typed::ParquetPaths;
pub use typed::{
    ArrowList, ArrowRow, ArrowStruct, OwnedGraphPath, OwnedSearchResult, PayloadField, TypedKernel,
    TypedPayloadCache,
};
pub(crate) use typed::{read_parquet_tables, read_parquet_topology};

/// One materialized path returned by a traversal.
///
/// IDs are borrowed from the graph. For integer-ID graphs the variants are
/// [`GraphId::U64`](crate::graph::GraphId::U64); for string-ID graphs they are
/// [`GraphId::Str`](crate::graph::GraphId::Str).
#[derive(Debug, Clone, PartialEq)]
pub struct GraphPath<'a, S = StateRow> {
    /// External node IDs in path order, including the start and final node.
    pub nodes: Vec<GraphId<'a>>,
    /// Edge IDs in path order.
    pub edges: Vec<GraphId<'a>>,
    /// Final named state after the last accepted edge.
    ///
    /// For a zero-edge path this is the kernel's initial state.
    pub state: S,
    /// Optional per-node state history in path order.
    ///
    /// Present only when [`SearchOptions::intermediate_states`]
    /// is enabled. The first entry is the initial state at the start node; the
    /// final entry equals [`GraphPath::state`].
    pub intermediate_states: Option<Vec<S>>,
}

/// Result of evaluating one candidate edge.
#[derive(Debug, Clone, PartialEq)]
pub enum Transition<S> {
    /// Reject the edge without creating child state.
    Reject,
    /// Accept the edge and continue traversal from the child state.
    Continue(S),
    /// Accept the edge, emit the path, and continue expanding it.
    Yield(S),
    /// Accept the edge and emit the completed path without expanding it.
    Complete(S),
}

/// Result of a graph traversal.
///
/// `paths` contains paths emitted by `Yield` or `Complete`, not other frontier states.
/// Use `stats` to inspect how much work was evaluated.
#[derive(Debug)]
pub struct SearchResult<'a, S = StateRow> {
    /// Materialized paths. Order is unspecified when parallel traversal is enabled.
    pub paths: Vec<GraphPath<'a, S>>,
    /// Counters for the completed work.
    pub stats: SearchStats,
}

/// Deterministic first emitted path plus traversal counters.
#[derive(Debug)]
pub struct FirstResult<'a, S = StateRow> {
    pub path: Option<GraphPath<'a, S>>,
    pub stats: SearchStats,
}

impl<'a, S> SearchResult<'a, S> {
    pub(crate) fn into_first(mut self) -> FirstResult<'a, S> {
        FirstResult {
            path: self.paths.pop(),
            stats: self.stats,
        }
    }

    /// Converts path state at the result boundary without affecting traversal.
    pub(crate) fn try_map_state<T, E>(
        self,
        mut map: impl FnMut(&S) -> Result<T, E>,
    ) -> Result<SearchResult<'a, T>, E> {
        let paths = self
            .paths
            .into_iter()
            .map(|path| {
                let state = map(&path.state)?;
                let intermediate_states = path
                    .intermediate_states
                    .map(|states| states.iter().map(&mut map).collect())
                    .transpose()?;
                Ok(GraphPath {
                    nodes: path.nodes,
                    edges: path.edges,
                    state,
                    intermediate_states,
                })
            })
            .collect::<Result<Vec<_>, E>>()?;
        Ok(SearchResult {
            paths,
            stats: self.stats,
        })
    }
}

/// Traversal counters.
///
/// With parallel traversal, `max_paths` is a soft early-stop limit for in-flight
/// work. Returned paths are truncated exactly, while stats describe completed
/// evaluated work.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SearchStats {
    /// Number of resolved start nodes.
    pub start_nodes: usize,
    /// Number of path states allocated or created.
    pub path_entries: usize,
    /// Candidate edges evaluated by the DSL kernel.
    pub evaluated_edges: usize,
    /// Candidate edges evaluated in Rayon-backed parallel work.
    ///
    /// This is zero for serial traversal and for parallel requests that do not
    /// cross the engine's parallel-work threshold.
    pub parallel_edges: usize,
    /// Evaluated edges accepted by `visit`.
    pub accepted_edges: usize,
    /// Evaluated edges rejected by `visit`.
    pub rejected_edges: usize,
    /// Candidate edges skipped before evaluation because of revisit limits.
    pub skipped_revisits: usize,
    /// Paths emitted by `Complete` (or the DSL `stop` predicate).
    pub stopped_paths: usize,
    /// Maximum accepted-edge depth reached by any completed path state.
    pub max_depth: usize,
    /// Native node payload structs materialized by a lazy typed store.
    pub materialized_node_payloads: usize,
    /// Native edge payload structs materialized by a lazy typed store.
    pub materialized_edge_payloads: usize,
    /// Lazy Parquet payload read calls issued during typed native traversal.
    pub lazy_payload_read_calls: usize,
    /// Payload rows requested by lazy typed traversal.
    pub lazy_payload_requested_rows: usize,
    /// Physical rows selected from Parquet row groups for lazy payload reads.
    pub lazy_payload_selected_rows: usize,
    /// Parquet row groups selected for lazy payload reads.
    pub lazy_payload_row_groups: usize,
}
