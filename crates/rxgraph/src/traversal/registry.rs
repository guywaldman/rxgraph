//! Named native kernels registered by Rust plugins.
//!
//! Registration resolves to one boxed runner per search. Kernel evaluation
//! inside the traversal remains statically dispatched.

use std::result::Result;
use std::sync::Arc;

use anyhow::Result as AnyResult;
use serde::Serialize;

use crate::{
    Graph, StateRow,
    traversal::{
        Kernel, SearchOptions, SearchResult, TargetOptions,
        typed::{self, OwnedSearchResult, ParquetPaths, TypedKernel, TypedPayloadCache},
    },
};

// Re-exported so plugin crates can `rxgraph::plugin::inventory::submit!` without adding
// their own `inventory` dependency.
pub use inventory;

/// Object-safe seam that runs a fully-constructed kernel against a graph.
///
/// Used internally as the boxed type behind [`BoxedRun`]. Implemented by the
/// closure produced by [`boxed_run`].
pub trait RunKernel: Send + Sync {
    /// Runs the kernel against `graph` with `run` options.
    fn run<'g>(
        &self,
        graph: &'g Graph,
        run: SearchOptions,
    ) -> Result<SearchResult<'g>, crate::GraphError>;
    /// Optional pull capability. Eager-only custom runners retain source compatibility.
    fn stream(
        &self,
        _graph: Arc<Graph>,
        _run: SearchOptions,
    ) -> Result<Box<dyn super::NativeBatchStream>, crate::GraphError> {
        Err(crate::GraphError::message(
            "this native kernel runner does not support streaming",
        ))
    }
    /// Optional target-aware execution; custom runners may leave this unsupported.
    fn run_optimized<'g>(
        &self,
        _graph: &'g Graph,
        _run: SearchOptions,
        _options: TargetOptions,
        _memo_capacity: Option<usize>,
    ) -> Result<SearchResult<'g>, crate::GraphError> {
        Err(crate::GraphError::message(
            "this native kernel runner does not support target optimizations",
        ))
    }
    /// Optional target-aware pull execution.
    fn stream_optimized(
        &self,
        _graph: Arc<Graph>,
        _run: SearchOptions,
        _options: TargetOptions,
        _memo_capacity: Option<usize>,
    ) -> Result<Box<dyn super::NativeBatchStream>, crate::GraphError> {
        Err(crate::GraphError::message(
            "this native kernel runner does not support target optimizations",
        ))
    }
}

impl<F> RunKernel for F
where
    F: for<'g> Fn(&'g Graph, SearchOptions) -> Result<SearchResult<'g>, crate::GraphError>
        + Send
        + Sync,
{
    fn run<'g>(
        &self,
        graph: &'g Graph,
        run: SearchOptions,
    ) -> Result<SearchResult<'g>, crate::GraphError> {
        self(graph, run)
    }
}

/// A boxed, name-erased runnable search.
///
/// One virtual call per whole search; the inner traversal is statically
/// dispatched over the concrete kernel.
pub type BoxedRun = Box<dyn RunKernel>;

/// Factory function: parses params into a runnable kernel.
pub type MakeFn = fn(&serde_json::Value) -> Result<BoxedRun, crate::GraphError>;

/// A link-time registered kernel factory.
///
/// Submit one with [`inventory::submit!`] so [`build_kernel`] can find it:
///
/// ```ignore
/// rxgraph::plugin::inventory::submit! {
///     rxgraph::plugin::KernelEntry {
///         name: "my_kernel",
///         make: |params| Ok(rxgraph::plugin::boxed_run(MyKernel::from_params(params)?)),
///     }
/// }
/// ```
pub struct KernelEntry {
    /// Unique name used to look the kernel up.
    pub name: &'static str,
    /// Factory that builds a runnable kernel from JSON params.
    pub make: MakeFn,
}

inventory::collect!(KernelEntry);

/// Payload input for a registered typed kernel.
pub enum TypedSource<'a> {
    /// Decode the graph's Arrow payloads for this search.
    Arrow,
    /// Share the graph's decoded Arrow payloads across searches.
    Cached(&'a TypedPayloadCache),
    /// Read and decode Parquet payloads lazily.
    Parquet(&'a ParquetPaths),
}

/// Object-safe typed native runner.
pub trait RunTypedKernel: Send + Sync {
    fn run(
        &self,
        graph: &Graph,
        source: TypedSource<'_>,
        options: SearchOptions,
    ) -> Result<OwnedSearchResult, crate::GraphError>;

    /// Streams own their file paths and cache references.
    fn stream(
        &self,
        _graph: Arc<Graph>,
        _source: TypedSource<'_>,
        _options: SearchOptions,
    ) -> Result<Box<dyn super::NativeBatchStream>, crate::GraphError> {
        Err(crate::GraphError::message(
            "this typed native kernel runner does not support streaming",
        ))
    }
}

/// A boxed typed native runnable search.
pub type BoxedTypedRun = Box<dyn RunTypedKernel>;

/// Typed factory function: parses params into a typed runnable kernel.
pub type MakeTypedFn = fn(&serde_json::Value) -> Result<BoxedTypedRun, crate::GraphError>;

/// A link-time registered typed native kernel factory.
pub struct TypedKernelEntry {
    /// Unique name used to look the kernel up.
    pub name: &'static str,
    /// Factory that builds a typed runnable kernel from JSON params.
    pub make: MakeTypedFn,
}

inventory::collect!(TypedKernelEntry);

/// Wraps a concrete [`Kernel`] into a [`BoxedRun`].
///
/// The kernel is cloned for each search so the boxed closure can be reused.
pub fn boxed_run<K>(kernel: K) -> BoxedRun
where
    K: Kernel + Clone + Send + Sync + 'static,
    K::State: Send + Sync + Clone + Serialize,
{
    boxed_run_with_state_encoder(kernel, encode_state)
}

/// Wraps a kernel with an explicit result-state encoder.
pub fn boxed_run_with_state_encoder<K, F>(kernel: K, encode: F) -> BoxedRun
where
    K: Kernel + Clone + Send + Sync + 'static,
    K::State: Send + Sync + Clone,
    F: Fn(&K::State) -> Result<StateRow, crate::GraphError> + Send + Sync + 'static,
{
    struct Runner<K, F>(K, Arc<F>);

    impl<K, F> RunKernel for Runner<K, F>
    where
        K: Kernel + Clone + Send + Sync + 'static,
        K::State: Send + Sync + Clone,
        F: Fn(&K::State) -> Result<StateRow, crate::GraphError> + Send + Sync + 'static,
    {
        fn run<'g>(
            &self,
            graph: &'g Graph,
            run: SearchOptions,
        ) -> Result<SearchResult<'g>, crate::GraphError> {
            graph
                .search(self.0.clone(), run)?
                .try_map_state(|state| (self.1)(state))
        }
        fn stream(
            &self,
            graph: Arc<Graph>,
            run: SearchOptions,
        ) -> Result<Box<dyn super::NativeBatchStream>, crate::GraphError> {
            super::stream::graph_stream(graph, self.0.clone(), Arc::clone(&self.1), run)
        }
        fn run_optimized<'g>(
            &self,
            graph: &'g Graph,
            run: SearchOptions,
            options: TargetOptions,
            memo_capacity: Option<usize>,
        ) -> Result<SearchResult<'g>, crate::GraphError> {
            if memo_capacity.unwrap_or(0) > 0 {
                return Err(crate::GraphError::message(
                    "this native kernel runner does not support memoization",
                ));
            }
            graph
                .search(self.0.clone(), run.with_optimizations(options))?
                .try_map_state(|state| (self.1)(state))
        }
        fn stream_optimized(
            &self,
            graph: Arc<Graph>,
            run: SearchOptions,
            options: TargetOptions,
            memo_capacity: Option<usize>,
        ) -> Result<Box<dyn super::NativeBatchStream>, crate::GraphError> {
            if memo_capacity.unwrap_or(0) > 0 {
                return Err(crate::GraphError::message(
                    "this native kernel runner does not support memoization",
                ));
            }
            super::stream::graph_stream(
                graph,
                self.0.clone(),
                Arc::clone(&self.1),
                run.with_optimizations(options),
            )
        }
    }

    Box::new(Runner(kernel, Arc::new(encode)))
}

/// Wraps a kernel that explicitly permits bounded transition memoization.
pub fn boxed_memoizable_run<K>(kernel: K) -> BoxedRun
where
    K: super::MemoizableKernel + Clone + Send + Sync + 'static,
    K::State: Send + Sync + Clone + Serialize,
{
    struct Runner<K>(K);
    impl<K> RunKernel for Runner<K>
    where
        K: super::MemoizableKernel + Clone + Send + Sync + 'static,
        K::State: Send + Sync + Clone + Serialize,
    {
        fn run<'g>(
            &self,
            graph: &'g Graph,
            run: SearchOptions,
        ) -> Result<SearchResult<'g>, crate::GraphError> {
            graph
                .search(self.0.clone(), run)?
                .try_map_state(encode_state)
        }
        fn stream(
            &self,
            graph: Arc<Graph>,
            run: SearchOptions,
        ) -> Result<Box<dyn super::NativeBatchStream>, crate::GraphError> {
            super::stream::graph_stream(
                graph,
                self.0.clone(),
                Arc::new(encode_state::<K::State>),
                run,
            )
        }
        fn run_optimized<'g>(
            &self,
            graph: &'g Graph,
            run: SearchOptions,
            options: TargetOptions,
            memo_capacity: Option<usize>,
        ) -> Result<SearchResult<'g>, crate::GraphError> {
            if let Some(capacity) = memo_capacity.filter(|&n| n > 0) {
                graph
                    .search(
                        self.0.clone().memoized(capacity),
                        run.with_optimizations(options),
                    )?
                    .try_map_state(encode_state)
            } else {
                graph
                    .search(self.0.clone(), run.with_optimizations(options))?
                    .try_map_state(encode_state)
            }
        }
        fn stream_optimized(
            &self,
            graph: Arc<Graph>,
            run: SearchOptions,
            options: TargetOptions,
            memo_capacity: Option<usize>,
        ) -> Result<Box<dyn super::NativeBatchStream>, crate::GraphError> {
            if let Some(capacity) = memo_capacity.filter(|&n| n > 0) {
                super::stream::graph_stream(
                    graph,
                    self.0.clone().memoized(capacity),
                    Arc::new(encode_state::<K::State>),
                    run.with_optimizations(options),
                )
            } else {
                super::stream::graph_stream(
                    graph,
                    self.0.clone(),
                    Arc::new(encode_state::<K::State>),
                    run.with_optimizations(options),
                )
            }
        }
    }
    Box::new(Runner(kernel))
}

pub(crate) fn encode_state<T: Serialize>(state: &T) -> Result<StateRow, crate::GraphError> {
    super::state_encoder::encode(state).map_err(Into::into)
}

/// Wraps a concrete [`TypedKernel`] into a boxed typed native runner.
pub fn boxed_typed_run<K>(kernel: K) -> BoxedTypedRun
where
    K: TypedKernel + Clone + Send + Sync + 'static,
    K::Node: Send + Sync + 'static,
    K::Edge: Send + Sync + 'static,
    K::State: Send + Sync + Clone + Serialize,
{
    struct Runner<K>(K);

    impl<K> RunTypedKernel for Runner<K>
    where
        K: TypedKernel + Clone + Send + Sync + 'static,
        K::Node: Send + Sync + 'static,
        K::Edge: Send + Sync + 'static,
        K::State: Send + Sync + Clone + Serialize,
    {
        fn run(
            &self,
            graph: &Graph,
            source: TypedSource<'_>,
            options: SearchOptions,
        ) -> Result<OwnedSearchResult, crate::GraphError> {
            let kernel = self.0.clone();
            match source {
                TypedSource::Arrow => typed::run_typed_eager(graph, kernel, options),
                TypedSource::Cached(cache) => {
                    typed::run_typed_eager_cached(graph, cache, kernel, options)
                }
                TypedSource::Parquet(paths) => {
                    typed::run_typed_parquet_lazy(graph, paths.clone(), kernel, options)
                }
            }
            .map_err(Into::into)
        }

        fn stream(
            &self,
            graph: Arc<Graph>,
            source: TypedSource<'_>,
            options: SearchOptions,
        ) -> Result<Box<dyn super::NativeBatchStream>, crate::GraphError> {
            let kernel = self.0.clone();
            match source {
                TypedSource::Arrow => typed::stream_typed_eager_cached(
                    graph,
                    &TypedPayloadCache::default(),
                    kernel,
                    options,
                ),
                TypedSource::Cached(cache) => {
                    typed::stream_typed_eager_cached(graph, cache, kernel, options)
                }
                TypedSource::Parquet(paths) => {
                    typed::stream_typed_parquet_lazy(graph, paths.clone(), kernel, options)
                }
            }
            .map_err(Into::into)
        }
    }

    Box::new(Runner(kernel))
}

/// Builds a runnable kernel by name from JSON params.
///
/// Errors list the available kernel names when `name` is unknown.
pub fn build_kernel(name: &str, params: &serde_json::Value) -> Result<BoxedRun, crate::GraphError> {
    if let Some(kernel) = try_build_kernel(name, params)? {
        return Ok(kernel);
    }

    Err(crate::GraphError::message(format!(
        "unknown kernel {name:?}; available kernels: {}",
        available_names().join(", ")
    )))
}

/// Attempts to build a runnable legacy/native kernel.
pub(crate) fn try_build_kernel(
    name: &str,
    params: &serde_json::Value,
) -> AnyResult<Option<BoxedRun>> {
    for entry in inventory::iter::<KernelEntry> {
        if entry.name == name {
            return (entry.make)(params).map(Some).map_err(Into::into);
        }
    }

    Ok(None)
}

/// Builds a typed native runnable kernel by name from JSON params.
pub fn build_typed_kernel(
    name: &str,
    params: &serde_json::Value,
) -> Result<BoxedTypedRun, crate::GraphError> {
    if let Some(kernel) = try_build_typed_kernel(name, params)? {
        return Ok(kernel);
    }

    Err(crate::GraphError::message(format!(
        "unknown typed kernel {name:?}; available typed kernels: {}",
        available_typed_names().join(", ")
    )))
}

/// Attempts to build a typed native runnable kernel.
pub(crate) fn try_build_typed_kernel(
    name: &str,
    params: &serde_json::Value,
) -> AnyResult<Option<BoxedTypedRun>> {
    for entry in inventory::iter::<TypedKernelEntry> {
        if entry.name == name {
            return (entry.make)(params).map(Some).map_err(Into::into);
        }
    }
    Ok(None)
}

fn available_names() -> Vec<&'static str> {
    let mut names: Vec<_> = inventory::iter::<KernelEntry>
        .into_iter()
        .map(|entry| entry.name)
        .collect();
    names.sort();
    names.dedup();
    names
}

fn available_typed_names() -> Vec<&'static str> {
    let mut names = inventory::iter::<TypedKernelEntry>
        .into_iter()
        .map(|e| e.name)
        .collect::<Vec<_>>();
    names.sort();
    names.dedup();
    names
}
