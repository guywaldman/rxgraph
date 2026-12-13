//! High-performance directed graphs and stateful traversal.
//!
//! Build a typed graph with [`Graph::from_parts`] and search it with a [`Kernel`].
//! Columnar graphs support registered and Rust columnar kernels.

mod arrow;
mod error;
mod examples;
mod graph;
#[cfg(feature = "python")]
mod python;
mod traversal;
mod value;

pub use error::{GraphError, GraphErrorKind, SearchError};
#[doc(hidden)]
pub use graph::Graph as GraphStorage;
#[cfg(feature = "algorithms")]
pub use graph::ShortestPathIndex;
pub use graph::{
    BuildOptions, Edge, EdgeId, GraphRows, Neighbor, Node, NodeId, ReachIndex, ReachSpec,
};
#[cfg(feature = "display")]
pub use graph::{Dot, Mermaid};
/// An owned graph whose `N` and `E` types are node and edge payloads.
///
/// ```
/// use rxgraph::Graph;
///
/// struct Network {
///     graph: Graph<&'static str, u32>,
/// }
///
/// let network = Network {
///     graph: Graph::from_parts(["Home", "Airport"], [(0_usize, 1_usize, 12_u32)])?,
/// };
/// assert_eq!(network.graph.node_count(), 2);
/// # Ok::<(), rxgraph::GraphError>(())
/// ```
pub type Graph<N = (), E = ()> =
    GraphStorage<native::Native<'static, native::InMemoryPayloads<N, E>>>;
/// A topology or Arrow-backed graph.
pub type ColumnarGraph = GraphStorage<()>;
pub use traversal::native::{EdgeCtx, ImplicitGraph, Kernel, StartCtx, TargetCtx};
pub use traversal::{
    ArrowList, ArrowRow, ArrowStruct, FirstResult, GraphPath, SearchOptions, SearchResult,
    SearchStats, SearchTimeout, TargetOptions, Transition, TraversalStrategy, native,
};
pub use value::{StateRow, Value};

/// Registration and columnar payload decoding for Rust kernels exposed to Python.
pub mod plugin {
    #[cfg(feature = "python")]
    pub use crate::python::register;
    pub use crate::traversal::{
        BoxedRun, BoxedTypedRun, EdgeCtx as ColumnarEdgeCtx, EdgeField, FieldValue,
        GraphSearchStream, Kernel as ColumnarKernel, KernelEntry, MemoOptions, MemoizableKernel,
        MemoizedGraphSearchStream, MemoizedKernel, NativeBatchStream, NodeField, OwnedGraphPath,
        OwnedSearchResult, ParquetPaths, PayloadField, RunKernel, RunTypedKernel,
        TargetCtx as ColumnarTargetCtx, TypedKernel, TypedKernelEntry, TypedPayloadCache,
        TypedSource, boxed_memoizable_run, boxed_run, boxed_typed_run, build_kernel,
        build_typed_kernel, inventory,
    };
}

pub(crate) use graph::{EdgeIndex, NodeIndex};
