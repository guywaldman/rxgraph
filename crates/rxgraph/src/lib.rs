//! High-performance directed graphs and stateful traversal.
//!
//! Build a typed graph with [`Graph::from_parts`] or
//! [`Graph::from_parquet_lazy`] and search it with a [`Kernel`].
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
pub use graph::{
    Dot, Edge, EdgeIndex, EdgeRef, Graph, GraphId, GraphRows, Node, NodeIndex, NodeRef, ReachIndex,
    ReachSpec,
};
pub use traversal::native::{EdgeCtx, ImplicitGraph, Kernel, StartCtx, TargetCtx};
pub use traversal::{
    ArrowList, ArrowRow, ArrowStruct, Evaluation, FirstResult, GraphPath, SearchOptions,
    SearchResult, SearchStats, SearchTimeout, TargetOptions, Transition, TraversalStrategy, native,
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
