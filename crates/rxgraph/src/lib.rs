//! High-performance directed graphs and stateful traversal.
//!
//! Build a graph with [`Graph::from_topology`], [`Graph::from_arrow`], or
//! [`Graph::from_parquet`]. Use [`Graph::search`] with a Rust [`Kernel`] or
//! [`DslKernel`] and [`SearchOptions`]. [`Graph::from_parts`] and
//! [`Graph::from_parquet_lazy`] build typed payload graphs for [`native::Kernel`].

mod arrow;
mod dsl;
mod examples;
mod graph;
#[cfg(feature = "python")]
mod python;
mod traversal;

pub use dsl::{DslExpr, DslKernel, Scalar, StateRow, Value};
pub use graph::{EdgeId, Graph, GraphId, NodeId, OwnedGraphId, ReachIndex, ReachSpec};
pub use traversal::{
    ArrowList, ArrowRow, ArrowStruct, EdgeCtx, EdgeField, Evaluation, FieldValue, FirstResult,
    GraphPath, GraphSearchStream, Kernel, MemoOptions, MemoizableKernel, MemoizedGraphSearchStream,
    MemoizedKernel, NodeField, SearchKernel, SearchOptions, SearchResult, SearchStats,
    SearchTimeout, TargetCtx, TargetOptions, Transition, TraversalStrategy, native,
};

/// Registration and columnar payload decoding for Rust kernels exposed to Python.
pub mod plugin {
    #[cfg(feature = "python")]
    pub use crate::python::register;
    pub use crate::traversal::{
        BoxedRun, BoxedTypedRun, KernelEntry, NativeBatchStream, OwnedGraphPath, OwnedSearchResult,
        ParquetPaths, PayloadField, RunKernel, RunTypedKernel, TypedKernel, TypedKernelEntry,
        TypedPayloadCache, TypedSource, boxed_memoizable_run, boxed_run, boxed_typed_run,
        build_kernel, build_typed_kernel, inventory,
    };
}
