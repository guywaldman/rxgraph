use crate::{
    DslKernel, Evaluation, Graph, GraphId, OwnedGraphId, SearchOptions, SearchResult, SearchStats,
    StateRow, TargetOptions, TraversalStrategy, Value,
    plugin::{OwnedSearchResult, ParquetPaths, TypedPayloadCache, TypedSource},
    traversal::{try_build_kernel, try_build_typed_kernel},
};
use pyo3::{
    Borrowed,
    conversion::IntoPyObjectExt,
    exceptions::{PyRuntimeError, PyTimeoutError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyAny, PyDict, PyList, PyString, PyType},
};
use pyo3_arrow::{PyRecordBatch, PyTable};
use rayon::ThreadPoolBuilder;
use std::{path::PathBuf, sync::Arc, thread, time::Duration};
mod stream;
use stream::PySearchStream;

/// Registers all rxgraph native classes and functions into a Python module.
///
/// The canonical `rxgraph` wheel calls this from its `#[pymodule]`. Downstream
/// kernel plugins should normally use [`crate::plugin!`] instead, which registers
/// kernels and emits the PyO3 module wrapper.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    initialize_rayon_pool();

    m.add_class::<PyGraph>()?;
    m.add_class::<PyNodeIterator>()?;
    m.add_class::<PyEdgeIterator>()?;
    m.add_class::<PyKernel>()?;
    m.add_class::<PySearchResult>()?;
    m.add_class::<PySearchStream>()?;
    m.add_class::<PySearchStats>()?;
    m.add_class::<PySearchPath>()?;
    m.add_function(wrap_pyfunction!(rayon_thread_count, m)?)?;
    Ok(())
}

/// Declares a Python extension module that exposes one or more native kernels.
///
/// Each factory must parse a JSON params object into a concrete
/// `rxgraph::Kernel`.
///
/// ```ignore
/// rxgraph::plugin! {
///     module = _native;
///     "hop_budget" => HopBudget::from_params,
/// }
/// ```
#[macro_export]
macro_rules! plugin {
    (
        module = $module:ident;
        $($name:literal => $factory:expr),+ $(,)?
    ) => {
        $(
            $crate::plugin::inventory::submit! {
                $crate::plugin::KernelEntry {
                    name: $name,
                    make: |params| Ok($crate::plugin::boxed_run(($factory)(params)?)),
                }
            }
        )+

        #[::pyo3::pymodule]
        fn $module(
            m: &::pyo3::Bound<'_, ::pyo3::types::PyModule>,
        ) -> ::pyo3::PyResult<()> {
            $crate::plugin::register(m)
        }
    };
}

/// Declares a Python extension module that exposes typed native kernels.
#[macro_export]
macro_rules! typed_plugin {
    (
        module = $module:ident;
        $($name:literal => $factory:expr),+ $(,)?
    ) => {
        $(
            $crate::plugin::inventory::submit! {
                $crate::plugin::TypedKernelEntry {
                    name: $name,
                    make: |params| Ok($crate::plugin::boxed_typed_run(($factory)(params)?)),
                }
            }
        )+

        #[::pyo3::pymodule]
        fn $module(
            m: &::pyo3::Bound<'_, ::pyo3::types::PyModule>,
        ) -> ::pyo3::PyResult<()> {
            $crate::plugin::register(m)
        }
    };
}

fn initialize_rayon_pool() {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let _ = ThreadPoolBuilder::new().num_threads(threads).build_global();
}

#[pyfunction]
fn rayon_thread_count() -> usize {
    rayon::current_num_threads()
}

#[pyclass(name = "Graph", unsendable)]
struct PyGraph {
    inner: Arc<Graph>,
    parquet: Option<PyParquetPayloads>,
    typed_cache: TypedPayloadCache,
}

fn python_id(py: Python<'_>, id: GraphId<'_>) -> PyResult<Py<PyAny>> {
    match id {
        GraphId::U64(id) => id.into_py_any(py),
        GraphId::Str(id) => id.into_py_any(py),
    }
}

#[pyclass(name = "_NodeIterator")]
struct PyNodeIterator {
    graph: Arc<Graph>,
    index: usize,
}

#[pymethods]
impl PyNodeIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(usize, Py<PyAny>)>> {
        let Some(id) = self.graph.repo.external_node(self.index as u32) else {
            return Ok(None);
        };
        let item = (self.index, python_id(py, id)?);
        self.index += 1;
        Ok(Some(item))
    }
}

#[pyclass(name = "_EdgeIterator")]
struct PyEdgeIterator {
    graph: Arc<Graph>,
    source: usize,
    index: usize,
}

type PyEdgeRow = (u32, Py<PyAny>, Py<PyAny>, Py<PyAny>);

#[pymethods]
impl PyEdgeIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<PyEdgeRow>> {
        while self.source < self.graph.node_count() {
            let (edges, destinations) = self.graph.repo.outgoing_slice(self.source as u32);
            if let Some(&edge) = edges.get(self.index) {
                let repo = &self.graph.repo;
                let result = (
                    edge,
                    python_id(py, repo.external_edge(edge).expect("valid edge"))?,
                    python_id(
                        py,
                        repo.external_node(self.source as u32)
                            .expect("valid source"),
                    )?,
                    python_id(
                        py,
                        repo.external_node(destinations[self.index])
                            .expect("valid destination"),
                    )?,
                );
                self.index += 1;
                return Ok(Some(result));
            }
            self.source += 1;
            self.index = 0;
        }
        Ok(None)
    }
}

#[derive(Clone)]
struct PyParquetPayloads {
    paths: ParquetPaths,
    mode: PayloadMode,
}

#[derive(Clone, Copy)]
enum PayloadMode {
    Eager,
    Lazy,
}

impl PyGraph {
    fn typed_source(&self) -> TypedSource<'_> {
        match &self.parquet {
            Some(parquet) if matches!(parquet.mode, PayloadMode::Lazy) => {
                TypedSource::Parquet(&parquet.paths)
            }
            _ => TypedSource::Cached(&self.typed_cache),
        }
    }
}

#[pymethods]
impl PyGraph {
    fn _nodes(&self) -> PyNodeIterator {
        PyNodeIterator {
            graph: Arc::clone(&self.inner),
            index: 0,
        }
    }
    fn _edges(&self) -> PyEdgeIterator {
        PyEdgeIterator {
            graph: Arc::clone(&self.inner),
            source: 0,
            index: 0,
        }
    }
    fn _node_payloads(&self, py: Python<'_>) -> PyResult<Py<PyRecordBatch>> {
        Py::new(py, PyRecordBatch::new(self.inner.node_payloads().clone()))
    }
    fn _edge_payloads(&self, py: Python<'_>) -> PyResult<Py<PyRecordBatch>> {
        Py::new(py, PyRecordBatch::new(self.inner.edge_payloads().clone()))
    }
    #[new]
    #[pyo3(signature = (nodes, edges))]
    fn new(nodes: PyTable, edges: PyTable) -> PyResult<Self> {
        Ok(Self {
            inner: Arc::new(
                Graph::from_arrow(one_batch(nodes, "nodes")?, one_batch(edges, "edges")?)
                    .map_err(to_py_value_err)?,
            ),
            parquet: None,
            typed_cache: TypedPayloadCache::default(),
        })
    }

    #[classmethod]
    #[pyo3(signature = (nodes, edges, payloads = "eager"))]
    fn from_parquet(
        _cls: &Bound<'_, PyType>,
        nodes: PathBuf,
        edges: PathBuf,
        payloads: &str,
    ) -> PyResult<Self> {
        let mode = parse_payload_mode(payloads)?;
        let paths = ParquetPaths { nodes, edges };
        let inner = match mode {
            PayloadMode::Eager => Graph::from_parquet(paths.nodes.clone(), paths.edges.clone()),
            PayloadMode::Lazy => {
                Graph::from_parquet_topology(paths.nodes.clone(), paths.edges.clone())
            }
        }
        .map_err(to_py_value_err)?;
        Ok(Self {
            inner: Arc::new(inner),
            parquet: Some(PyParquetPayloads { paths, mode }),
            typed_cache: TypedPayloadCache::default(),
        })
    }

    #[pyo3(signature = (kernel, start_nodes, max_depth = None, max_paths = None, strategy = "dfs", parallel = true, intermediate_states = false, progress = false, max_visits_per_node = 1, timeout = None, max_visits_per_cycle = None))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python<'_>,
        kernel: &PyKernel,
        start_nodes: Vec<PyGraphId>,
        max_depth: Option<usize>,
        max_paths: Option<usize>,
        strategy: &str,
        parallel: bool,
        intermediate_states: bool,
        progress: bool,
        max_visits_per_node: usize,
        timeout: Option<f64>,
        max_visits_per_cycle: Option<usize>,
    ) -> PyResult<PySearchResult> {
        let options = SearchOptions {
            start_nodes: start_nodes.into_iter().map(|id| id.0).collect(),
            max_depth,
            max_paths,
            timeout: parse_timeout(timeout)?,
            strategy: parse_strategy(strategy)?,
            max_visits_per_node,
            max_visits_per_cycle,
            parallel,
            intermediate_states,
            progress,
            optimizations: None,
        };
        PySearchResult::from_result(
            py,
            self.inner
                .search(kernel.inner.clone(), options)
                .map_err(to_py_runtime_err)?,
        )
    }

    /// Run a named, natively-registered Rust kernel selected by `name` with
    /// runtime `params`.
    ///
    /// `params` is converted to a `serde_json::Value` and passed verbatim to
    /// `rxgraph::try_build_kernel`. The Python layer is responsible for translating
    /// any node-label-valued params (e.g. `target`) into engine IDs before
    /// calling this; no ID remapping happens here.
    ///
    /// Result marshalling is identical to the DSL `search` path.
    #[pyo3(signature = (name, params, start_nodes, max_depth = None, max_paths = None, strategy = "dfs", parallel = true, intermediate_states = false, progress = false, max_visits_per_node = 1, optimizations = None, timeout = None, max_visits_per_cycle = None))]
    #[allow(clippy::too_many_arguments)]
    fn search_kernel(
        &self,
        py: Python<'_>,
        name: &str,
        params: &Bound<'_, PyAny>,
        start_nodes: Vec<PyGraphId>,
        max_depth: Option<usize>,
        max_paths: Option<usize>,
        strategy: &str,
        parallel: bool,
        intermediate_states: bool,
        progress: bool,
        max_visits_per_node: usize,
        optimizations: Option<&Bound<'_, PyAny>>,
        timeout: Option<f64>,
        max_visits_per_cycle: Option<usize>,
    ) -> PyResult<PySearchResult> {
        let optimizations = parse_optimizations(optimizations)?;
        let params_json = py_dict_to_json(params)?;
        let run = SearchOptions {
            start_nodes: start_nodes.into_iter().map(|id| id.0).collect(),
            max_depth,
            max_paths,
            timeout: parse_timeout(timeout)?,
            strategy: parse_strategy(strategy)?,
            max_visits_per_node,
            max_visits_per_cycle,
            parallel,
            intermediate_states,
            progress,
            optimizations: None,
        };

        if let Some(kernel) = try_build_typed_kernel(name, &params_json).map_err(to_py_value_err)? {
            let run = SearchOptions {
                optimizations: typed_optimizations(optimizations)?,
                ..run
            };
            let result = kernel
                .run(&self.inner, self.typed_source(), run)
                .map_err(to_py_runtime_err)?;
            return PySearchResult::from_owned_result(py, result);
        }
        if self.parquet.is_some() {
            return Err(PyValueError::new_err(format!(
                "file-backed graph search requires a typed native kernel; {name:?} is not registered as typed"
            )));
        }

        if let Some(kernel) = try_build_kernel(name, &params_json).map_err(to_py_value_err)? {
            return PySearchResult::from_result(
                py,
                match optimizations {
                    Some((options, memo)) => kernel.run_optimized(&self.inner, run, options, memo),
                    None => kernel.run(&self.inner, run),
                }
                .map_err(to_py_runtime_err)?,
            );
        }

        Err(PyValueError::new_err(format!(
            "unknown kernel {name:?}; no legacy or typed native kernel is registered with that name"
        )))
    }

    #[pyo3(signature = (name, params, start_nodes, max_depth=None, max_paths=None, strategy="dfs", parallel=true, intermediate_states=false, progress=false, max_visits_per_node=1, batch_size=1024, optimizations=None, timeout=None, max_visits_per_cycle=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_kernel_batches(
        &self,
        name: &str,
        params: &Bound<'_, PyAny>,
        start_nodes: Vec<PyGraphId>,
        max_depth: Option<usize>,
        max_paths: Option<usize>,
        strategy: &str,
        parallel: bool,
        intermediate_states: bool,
        progress: bool,
        max_visits_per_node: usize,
        batch_size: usize,
        optimizations: Option<&Bound<'_, PyAny>>,
        timeout: Option<f64>,
        max_visits_per_cycle: Option<usize>,
    ) -> PyResult<PySearchStream> {
        let optimizations = parse_optimizations(optimizations)?;
        if batch_size == 0 {
            return Err(PyValueError::new_err("batch_size must be at least 1"));
        }
        if max_visits_per_node == 0 {
            return Err(PyValueError::new_err(
                "max_visits_per_node must be at least 1",
            ));
        }
        let params = py_dict_to_json(params)?;
        let run = SearchOptions {
            start_nodes: start_nodes.into_iter().map(|id| id.0).collect(),
            max_depth,
            max_paths,
            timeout: parse_timeout(timeout)?,
            strategy: parse_strategy(strategy)?,
            parallel,
            intermediate_states,
            progress,
            max_visits_per_node,
            max_visits_per_cycle,
            optimizations: None,
        };
        let graph = Arc::clone(&self.inner);
        let inner = if let Some(kernel) =
            try_build_typed_kernel(name, &params).map_err(to_py_value_err)?
        {
            let run = SearchOptions { optimizations: typed_optimizations(optimizations)?, ..run };
            kernel.stream(graph, self.typed_source(), run)
        } else if self.parquet.is_some() {
            return Err(PyValueError::new_err(format!(
                "file-backed graph search requires a typed native kernel; {name:?} is not registered as typed"
            )));
        } else if let Some(kernel) = try_build_kernel(name, &params).map_err(to_py_value_err)? {
            match optimizations { Some((options, memo)) => kernel.stream_optimized(graph, run, options, memo), None => kernel.stream(graph, run) }
        } else {
            return Err(PyValueError::new_err(format!("unknown kernel {name:?}")));
        }
        .map_err(to_py_runtime_err)?;
        Ok(PySearchStream {
            inner: Some(inner),
            batch_size,
            stats: SearchStats::default(),
            path_factory: None,
        })
    }

    #[pyo3(signature = (start, max_depth = None))]
    fn bfs(
        &self,
        py: Python<'_>,
        start: PyGraphId,
        max_depth: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        if let OwnedGraphId::U64(value) = &start.0
            && let Some(ids) = self
                .inner
                .bfs_u64(*value, max_depth)
                .map_err(to_py_value_err)?
        {
            return ids.into_py_any(py);
        }
        ids_to_py(
            py,
            self.inner
                .bfs(start.0, max_depth)
                .map_err(to_py_value_err)?,
        )
    }

    #[pyo3(signature = (start, max_depth = None))]
    fn dfs(
        &self,
        py: Python<'_>,
        start: PyGraphId,
        max_depth: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        if let OwnedGraphId::U64(value) = &start.0
            && let Some(ids) = self
                .inner
                .dfs_u64(*value, max_depth)
                .map_err(to_py_value_err)?
        {
            return ids.into_py_any(py);
        }
        ids_to_py(
            py,
            self.inner
                .dfs(start.0, max_depth)
                .map_err(to_py_value_err)?,
        )
    }

    /// Nodes that can reach any target, excluding all targets, in BFS order.
    fn ancestors_many(&self, py: Python<'_>, targets: Vec<PyGraphId>) -> PyResult<Py<PyAny>> {
        let numeric: Option<Vec<_>> = targets
            .iter()
            .map(|target| match &target.0 {
                OwnedGraphId::U64(value) => Some(*value),
                _ => None,
            })
            .collect();
        if let Some(targets) = numeric
            && let Some(ids) = self
                .inner
                .ancestors_many_u64(&targets)
                .map_err(to_py_value_err)?
        {
            return ids.into_py_any(py);
        }
        let targets: Vec<_> = targets.iter().map(|target| target.0.as_ref()).collect();
        ids_to_py(
            py,
            self.inner
                .ancestors_many(&targets)
                .map_err(to_py_value_err)?,
        )
    }

    /// Nodes reachable from any source, excluding all sources, in BFS order.
    fn descendants_many(&self, py: Python<'_>, sources: Vec<PyGraphId>) -> PyResult<Py<PyAny>> {
        let numeric: Option<Vec<_>> = sources
            .iter()
            .map(|source| match &source.0 {
                OwnedGraphId::U64(value) => Some(*value),
                _ => None,
            })
            .collect();
        if let Some(sources) = numeric
            && let Some(ids) = self
                .inner
                .descendants_many_u64(&sources)
                .map_err(to_py_value_err)?
        {
            return ids.into_py_any(py);
        }
        let sources: Vec<_> = sources.iter().map(|source| source.0.as_ref()).collect();
        ids_to_py(
            py,
            self.inner
                .descendants_many(&sources)
                .map_err(to_py_value_err)?,
        )
    }

    fn shortest_path(
        &self,
        py: Python<'_>,
        source: PyGraphId,
        target: PyGraphId,
    ) -> PyResult<Option<Py<PyAny>>> {
        if let (OwnedGraphId::U64(source), OwnedGraphId::U64(target)) = (&source.0, &target.0)
            && let Some(path) = self
                .inner
                .shortest_path_u64(*source, *target)
                .map_err(to_py_value_err)?
        {
            return path.map(|path| path.into_py_any(py)).transpose();
        }
        self.inner
            .shortest_path(source.0, target.0)
            .map_err(to_py_value_err)?
            .map(|path| ids_to_py(py, path))
            .transpose()
    }

    fn out_degrees(&self) -> Vec<usize> {
        self.inner.out_degrees()
    }

    fn in_degrees(&self) -> Vec<usize> {
        self.inner.in_degrees()
    }

    fn degrees(&self) -> Vec<usize> {
        self.inner.degrees()
    }

    fn weakly_connected_components(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(components) = self.inner.weakly_connected_components_u64() {
            return components.into_py_any(py);
        }
        components_to_py(py, self.inner.weakly_connected_components())
    }

    #[getter]
    fn node_count(&self) -> usize {
        self.inner.node_count()
    }

    #[getter]
    fn edge_count(&self) -> usize {
        self.inner.edge_count()
    }

    /// Replaces the payload tables in place, reusing the existing topology.
    ///
    /// Used by lazy graphs to have column-projected payload batches before a search.
    /// This is only used for optimizations, for example in cases where nodes/edges contain many columns
    /// and we want to lazily pull their payloads to reduce memory strain.
    /// Each table must have one row per node/edge in internal-ID order.
    fn set_payloads(&mut self, nodes: PyTable, edges: PyTable) -> PyResult<()> {
        Arc::get_mut(&mut self.inner)
            .ok_or_else(|| {
                PyRuntimeError::new_err("cannot replace payloads while a search stream is open")
            })?
            .set_payloads(one_batch(nodes, "nodes")?, one_batch(edges, "edges")?)
            .map_err(to_py_value_err)?;
        self.typed_cache = TypedPayloadCache::default();
        Ok(())
    }
}

fn one_batch(table: PyTable, label: &str) -> PyResult<arrow::record_batch::RecordBatch> {
    let (mut batches, _) = table.into_inner();
    if batches.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "{label} must be a single Arrow record batch"
        )));
    }
    Ok(batches.remove(0))
}

#[pyclass(name = "Kernel", unsendable)]
struct PyKernel {
    inner: DslKernel,
}

#[pymethods]
impl PyKernel {
    #[new]
    #[pyo3(signature = (visit, next_state, stop, initial_state, emit = None))]
    fn new(
        visit: &Bound<'_, PyAny>,
        next_state: &Bound<'_, PyDict>,
        stop: &Bound<'_, PyAny>,
        initial_state: &Bound<'_, PyDict>,
        emit: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let next_state = next_state
            .iter()
            .map(|(key, value)| {
                let key = key
                    .cast::<PyString>()
                    .map_err(|_| PyTypeError::new_err("next_state keys must be strings"))?
                    .to_str()?
                    .to_string();
                Ok((key, serialize_polars_expr(&value)?))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let initial_state = initial_state
            .iter()
            .map(|(key, value)| {
                let key = key
                    .cast::<PyString>()
                    .map_err(|_| PyTypeError::new_err("initial_state keys must be strings"))?
                    .to_str()?
                    .to_string();
                Ok((key, py_to_value(&value)?))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let mut inner = DslKernel::from_polars_json(
            &serialize_polars_expr(visit)?,
            next_state,
            &serialize_polars_expr(stop)?,
            initial_state,
        )
        .map_err(to_py_value_err)?;
        if let Some(emit) = emit {
            let expr = crate::DslExpr::from_polars_json(&serialize_polars_expr(emit)?)
                .map_err(to_py_value_err)?;
            inner = inner.with_emit(expr);
        }
        Ok(Self { inner })
    }
}

fn serialize_polars_expr(value: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(json) = value.extract::<String>() {
        return Ok(json);
    }

    let meta = value.getattr("meta").map_err(|_| {
        PyTypeError::new_err("expected a Polars Expr or serialized Polars expression JSON")
    })?;
    let kwargs = PyDict::new(value.py());
    kwargs.set_item("format", "json")?;
    meta.call_method("serialize", (), Some(&kwargs))?.extract()
}

#[pyclass(name = "SearchResult")]
struct PySearchResult {
    #[pyo3(get)]
    paths: Vec<PySearchPath>,
    #[pyo3(get)]
    stats: PySearchStats,
}

#[pymethods]
impl PySearchResult {
    /// Consume the binding representation once at the high-level Python boundary.
    fn _take_paths(&mut self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        std::mem::take(&mut self.paths)
            .into_iter()
            .map(|path| {
                let nodes = owned_ids_into_py(py, path.nodes)?;
                let edges = owned_ids_into_py(py, path.edges)?;
                let state = state_to_py(py, path.state)?;
                let history = path
                    .intermediate_states
                    .map(|states| states_to_py(py, states))
                    .transpose()?;
                (nodes, edges, state, history).into_py_any(py)
            })
            .collect()
    }
}

impl PySearchResult {
    fn from_result(py: Python<'_>, result: SearchResult<'_>) -> PyResult<Self> {
        Ok(Self {
            paths: result
                .paths
                .into_iter()
                .map(|path| PySearchPath::from_path(py, path))
                .collect::<PyResult<_>>()?,
            stats: result.stats.into(),
        })
    }

    fn from_owned_result(_py: Python<'_>, result: OwnedSearchResult) -> PyResult<Self> {
        Ok(Self {
            paths: result
                .paths
                .into_iter()
                .map(PySearchPath::from_owned_path)
                .collect(),
            stats: result.stats.into(),
        })
    }
}

pub(super) fn owned_paths_into_py(
    py: Python<'_>,
    paths: Vec<crate::plugin::OwnedGraphPath>,
    path_factory: Option<&Py<PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    paths
        .into_iter()
        .map(|path| {
            let nodes = owned_ids_into_py(py, path.nodes)?;
            let edges = owned_ids_into_py(py, path.edges)?;
            let state = state_to_py(py, path.state)?;
            let history = path
                .intermediate_states
                .map(|states| states_to_py(py, states))
                .transpose()?;
            match path_factory {
                Some(factory) => factory.call1(py, (nodes, edges, state, history)),
                None => (nodes, edges, state, history).into_py_any(py),
            }
        })
        .collect()
}

#[pyclass(name = "SearchStats", frozen, skip_from_py_object)]
#[derive(Clone)]
struct PySearchStats {
    #[pyo3(get)]
    start_nodes: usize,
    #[pyo3(get)]
    path_entries: usize,
    #[pyo3(get)]
    evaluated_edges: usize,
    #[pyo3(get)]
    parallel_edges: usize,
    #[pyo3(get)]
    accepted_edges: usize,
    #[pyo3(get)]
    rejected_edges: usize,
    #[pyo3(get)]
    skipped_revisits: usize,
    #[pyo3(get)]
    stopped_paths: usize,
    #[pyo3(get)]
    max_depth: usize,
    #[pyo3(get)]
    materialized_node_payloads: usize,
    #[pyo3(get)]
    materialized_edge_payloads: usize,
    #[pyo3(get)]
    lazy_payload_read_calls: usize,
    #[pyo3(get)]
    lazy_payload_requested_rows: usize,
    #[pyo3(get)]
    lazy_payload_selected_rows: usize,
    #[pyo3(get)]
    lazy_payload_row_groups: usize,
}

impl From<SearchStats> for PySearchStats {
    fn from(stats: SearchStats) -> Self {
        Self {
            start_nodes: stats.start_nodes,
            path_entries: stats.path_entries,
            evaluated_edges: stats.evaluated_edges,
            parallel_edges: stats.parallel_edges,
            accepted_edges: stats.accepted_edges,
            rejected_edges: stats.rejected_edges,
            skipped_revisits: stats.skipped_revisits,
            stopped_paths: stats.stopped_paths,
            max_depth: stats.max_depth,
            materialized_node_payloads: stats.materialized_node_payloads,
            materialized_edge_payloads: stats.materialized_edge_payloads,
            lazy_payload_read_calls: stats.lazy_payload_read_calls,
            lazy_payload_requested_rows: stats.lazy_payload_requested_rows,
            lazy_payload_selected_rows: stats.lazy_payload_selected_rows,
            lazy_payload_row_groups: stats.lazy_payload_row_groups,
        }
    }
}

#[pyclass(name = "SearchPath", frozen, skip_from_py_object)]
#[derive(Clone)]
struct PySearchPath {
    nodes: Vec<OwnedGraphId>,
    edges: Vec<OwnedGraphId>,
    state: StateRow,
    intermediate_states: Option<Vec<StateRow>>,
}

impl PySearchPath {
    fn from_path(_py: Python<'_>, path: crate::GraphPath<'_>) -> PyResult<Self> {
        Ok(Self {
            nodes: path.nodes.into_iter().map(GraphId::into_owned).collect(),
            edges: path.edges.into_iter().map(GraphId::into_owned).collect(),
            state: path.state,
            intermediate_states: path.intermediate_states,
        })
    }

    fn from_owned_path(path: crate::plugin::OwnedGraphPath) -> Self {
        Self {
            nodes: path.nodes,
            edges: path.edges,
            state: path.state,
            intermediate_states: path.intermediate_states,
        }
    }
}

#[pymethods]
impl PySearchPath {
    #[getter]
    fn nodes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        owned_ids_to_py(py, &self.nodes)
    }

    #[getter]
    fn edges(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        owned_ids_to_py(py, &self.edges)
    }

    #[getter]
    fn state(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        state_to_py(py, self.state.clone())
    }

    #[getter]
    fn intermediate_states(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.intermediate_states
            .as_ref()
            .map(|states| states_to_py(py, states.clone()))
            .transpose()
    }
}

struct PyGraphId(OwnedGraphId);

impl FromPyObject<'_, '_> for PyGraphId {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        if let Ok(value) = obj.extract::<u64>() {
            return Ok(Self(OwnedGraphId::U64(value)));
        }
        if let Ok(value) = obj.extract::<String>() {
            return Ok(Self(OwnedGraphId::Str(value)));
        }
        Err(PyTypeError::new_err("graph IDs must be int or str"))
    }
}

fn ids_to_py(py: Python<'_>, ids: Vec<GraphId<'_>>) -> PyResult<Py<PyAny>> {
    if ids.iter().all(|id| matches!(id, GraphId::U64(_))) {
        ids.into_iter()
            .map(|id| match id {
                GraphId::U64(value) => value,
                GraphId::Str(_) => unreachable!(),
            })
            .collect::<Vec<_>>()
            .into_py_any(py)
    } else {
        ids.into_iter()
            .map(|id| match id {
                GraphId::Str(value) => value.to_owned(),
                GraphId::U64(_) => unreachable!(),
            })
            .collect::<Vec<_>>()
            .into_py_any(py)
    }
}

fn owned_ids_into_py(py: Python<'_>, ids: Vec<OwnedGraphId>) -> PyResult<Py<PyAny>> {
    ids.into_iter()
        .map(|id| match id {
            OwnedGraphId::U64(n) => n.into_py_any(py),
            OwnedGraphId::Str(s) => s.into_py_any(py),
        })
        .collect::<PyResult<Vec<_>>>()?
        .into_py_any(py)
}

fn owned_ids_to_py(py: Python<'_>, ids: &[OwnedGraphId]) -> PyResult<Py<PyAny>> {
    if ids.iter().all(|id| matches!(id, OwnedGraphId::U64(_))) {
        ids.iter()
            .map(|id| match id {
                OwnedGraphId::U64(value) => *value,
                OwnedGraphId::Str(_) => unreachable!(),
            })
            .collect::<Vec<_>>()
            .into_py_any(py)
    } else {
        ids.iter()
            .map(|id| match id {
                OwnedGraphId::Str(value) => value.clone(),
                OwnedGraphId::U64(_) => unreachable!(),
            })
            .collect::<Vec<_>>()
            .into_py_any(py)
    }
}

fn states_to_py(py: Python<'_>, states: Vec<StateRow>) -> PyResult<Py<PyAny>> {
    let values = states
        .into_iter()
        .map(|state| state_to_py(py, state))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, values)?.into_any().unbind())
}

fn state_to_py(py: Python<'_>, state: StateRow) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    for (name, value) in state {
        dict.set_item(name, value_to_py(py, value)?)?;
    }
    Ok(dict.into_any().unbind())
}

fn value_to_py(py: Python<'_>, value: Value) -> PyResult<Py<PyAny>> {
    match value {
        Value::Null => Ok(py.None()),
        Value::Bool(value) => value.into_py_any(py),
        Value::I64(value) => value.into_py_any(py),
        Value::U64(value) => value.into_py_any(py),
        Value::F64(value) => value.into_py_any(py),
        Value::Str(value) => value.to_string().into_py_any(py),
        Value::List(values) => {
            let values = values
                .into_iter()
                .map(|value| value_to_py(py, value))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, values)?.into_any().unbind())
        }
        Value::Struct(fields) => {
            let dict = PyDict::new(py);
            for (name, value) in fields {
                dict.set_item(name, value_to_py(py, value)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

fn components_to_py(py: Python<'_>, components: Vec<Vec<GraphId<'_>>>) -> PyResult<Py<PyAny>> {
    let u64_mode = components
        .iter()
        .flat_map(|component| component.iter())
        .all(|id| matches!(id, GraphId::U64(_)));

    if u64_mode {
        components
            .into_iter()
            .map(|component| {
                component
                    .into_iter()
                    .map(|id| match id {
                        GraphId::U64(value) => value,
                        GraphId::Str(_) => unreachable!(),
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
            .into_py_any(py)
    } else {
        components
            .into_iter()
            .map(|component| {
                component
                    .into_iter()
                    .map(|id| match id {
                        GraphId::Str(value) => value.to_owned(),
                        GraphId::U64(_) => unreachable!(),
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
            .into_py_any(py)
    }
}

fn py_to_value(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if value.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(value) = value.extract::<bool>() {
        return Ok(Value::Bool(value));
    }
    if let Ok(value) = value.extract::<u64>() {
        return Ok(Value::U64(value));
    }
    if let Ok(value) = value.extract::<i64>() {
        return Ok(Value::I64(value));
    }
    if let Ok(value) = value.extract::<f64>() {
        return Ok(Value::F64(value));
    }
    if let Ok(value) = value.cast::<PyString>() {
        return Ok(Value::Str(std::sync::Arc::from(value.to_str()?)));
    }
    if let Ok(values) = value.cast::<PyList>() {
        return values
            .iter()
            .map(|value| py_to_value(&value))
            .collect::<PyResult<Vec<_>>>()
            .map(Value::List);
    }
    if let Ok(fields) = value.cast::<PyDict>() {
        return fields
            .iter()
            .map(|(key, value)| {
                let key = key
                    .cast::<PyString>()
                    .map_err(|_| PyTypeError::new_err("struct keys must be strings"))?
                    .to_str()?
                    .to_string();
                Ok((key, py_to_value(&value)?))
            })
            .collect::<PyResult<Vec<_>>>()
            .map(Value::Struct);
    }

    Err(PyTypeError::new_err(format!(
        "cannot convert {} to DSL value",
        value.get_type().name()?
    )))
}

fn parse_timeout(seconds: Option<f64>) -> PyResult<Option<Duration>> {
    seconds
        .map(Duration::try_from_secs_f64)
        .transpose()
        .map_err(|err| PyValueError::new_err(format!("invalid timeout in seconds: {err}")))
}

fn parse_strategy(strategy: &str) -> PyResult<TraversalStrategy> {
    match strategy {
        "dfs" => Ok(TraversalStrategy::DepthFirst),
        "bfs" => Ok(TraversalStrategy::BreadthFirst),
        other => Err(PyValueError::new_err(format!(
            "unknown traversal strategy {other:?}; expected 'dfs' or 'bfs'"
        ))),
    }
}

fn parse_payload_mode(mode: &str) -> PyResult<PayloadMode> {
    match mode {
        "eager" => Ok(PayloadMode::Eager),
        "lazy" => Ok(PayloadMode::Lazy),
        other => Err(PyValueError::new_err(format!(
            "payloads must be 'eager' or 'lazy', got {other:?}"
        ))),
    }
}

/// Converts a Python value (None/bool/int/float/str/list/dict) into a
/// `serde_json::Value`.
///
/// Used for named-kernel `params`. `bool` is checked before the integer cases
/// because Python `bool` is a subclass of `int`. Dict keys must be strings.
fn py_dict_to_json(obj: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    if obj.is_none() {
        return Ok(serde_json::Value::Null);
    }
    if let Ok(value) = obj.extract::<bool>() {
        return Ok(serde_json::Value::Bool(value));
    }
    if let Ok(value) = obj.extract::<u64>() {
        return Ok(serde_json::Value::Number(value.into()));
    }
    if let Ok(value) = obj.extract::<i64>() {
        return Ok(serde_json::Value::Number(value.into()));
    }
    if let Ok(value) = obj.extract::<f64>() {
        return serde_json::Number::from_f64(value)
            .map(serde_json::Value::Number)
            .ok_or_else(|| PyValueError::new_err("cannot convert non-finite float to JSON"));
    }
    if let Ok(value) = obj.cast::<PyString>() {
        return Ok(serde_json::Value::String(value.to_str()?.to_string()));
    }
    if let Ok(values) = obj.cast::<PyList>() {
        return values
            .iter()
            .map(|value| py_dict_to_json(&value))
            .collect::<PyResult<Vec<_>>>()
            .map(serde_json::Value::Array);
    }
    if let Ok(fields) = obj.cast::<PyDict>() {
        let mut map = serde_json::Map::with_capacity(fields.len());
        for (key, value) in fields.iter() {
            let key = key
                .cast::<PyString>()
                .map_err(|_| PyTypeError::new_err("params keys must be strings"))?
                .to_str()?
                .to_string();
            map.insert(key, py_dict_to_json(&value)?);
        }
        return Ok(serde_json::Value::Object(map));
    }

    Err(PyTypeError::new_err(format!(
        "cannot convert {} to JSON params",
        obj.get_type().name()?
    )))
}

fn to_py_value_err(err: impl Into<anyhow::Error>) -> PyErr {
    let err = err.into();
    PyValueError::new_err(error_message(&err))
}

fn to_py_runtime_err(err: impl Into<anyhow::Error>) -> PyErr {
    let err = err.into();
    if err.chain().any(|cause| cause.is::<crate::SearchTimeout>()) {
        PyTimeoutError::new_err(err.to_string())
    } else {
        PyRuntimeError::new_err(error_message(&err))
    }
}

fn error_message(err: &anyhow::Error) -> String {
    let mut messages = Vec::new();
    for cause in err.chain() {
        let message = cause.to_string();
        if messages.last() != Some(&message) {
            messages.push(message);
        }
    }
    messages.join(": ")
}

fn typed_optimizations(
    options: Option<(TargetOptions, Option<usize>)>,
) -> PyResult<Option<TargetOptions>> {
    match options {
        Some((_, Some(capacity))) if capacity > 0 => Err(PyValueError::new_err(
            "memoization is unsupported for typed kernels",
        )),
        Some((options, _)) => Ok(Some(options)),
        None => Ok(None),
    }
}

fn parse_optimizations(
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<(TargetOptions, Option<usize>)>> {
    let Some(value) = value else { return Ok(None) };
    let dict = value
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("optimizations must be a mapping"))?;
    let mut options = TargetOptions::default();
    let mut memo_capacity = None;
    for (key, value) in dict.iter() {
        let key: String = key
            .extract()
            .map_err(|_| PyTypeError::new_err("optimization keys must be strings"))?;
        match key.as_str() {
            "evaluation" => {
                let value: String = value.extract().map_err(|_| {
                    PyTypeError::new_err("evaluation must be 'incremental' or 'lazy'")
                })?;
                options.evaluation = match value.as_str() {
                    "incremental" => Evaluation::Incremental,
                    "lazy" => Evaluation::Lazy,
                    _ => {
                        return Err(PyValueError::new_err(
                            "evaluation must be 'incremental' or 'lazy'",
                        ));
                    }
                };
            }
            "memo_capacity" => {
                if value.is_instance_of::<pyo3::types::PyBool>() {
                    return Err(PyTypeError::new_err(
                        "memo_capacity must be a nonnegative integer",
                    ));
                }
                memo_capacity = Some(value.extract::<usize>().map_err(|_| {
                    PyValueError::new_err("memo_capacity must be a nonnegative integer")
                })?);
            }
            "reverse" | "release_expanded" => {
                if !value.is_instance_of::<pyo3::types::PyBool>() {
                    return Err(PyTypeError::new_err(format!("{key} must be a bool")));
                }
                let flag: bool = value.extract()?;
                if key == "reverse" {
                    options.reverse = flag;
                } else {
                    options.release_expanded = flag;
                }
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown optimization {key:?}"
                )));
            }
        }
    }
    Ok(Some((options, memo_capacity)))
}
