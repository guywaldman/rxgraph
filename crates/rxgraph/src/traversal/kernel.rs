//! Native Rust traversal kernel abstraction.
//!
//! A [`Kernel`] maps each candidate edge `(src)-[edge]->(dest)` to one fused
//! [`Transition`](crate::Transition).
//!
//! The engine ([`Graph::search`](crate::Graph::search)) is generic
//! over `K: Kernel`, so a kernel's per-edge calls are statically dispatched -
//! there is no per-edge vtable.
//! (see `impl Kernel for BoundKernel`).
//!
//! [`EdgeCtx`] is the per-edge context handed to a kernel. Its typed payload
//! getters read Arrow columns through a [`PayloadCache`] that binds each
//! `(batch, column)` [`ColumnReader`] at most once and reuses it across all
//! edges of a search, so kernels in hot loops do not re-downcast/clone the
//! underlying Arrow array on every call.

use std::{borrow::Cow, cell::RefCell, collections::HashMap};

use anyhow::{Context, Result as AnyResult};
use arrow::{
    array::{Array, BooleanArray, Float64Array, Int64Array, UInt64Array},
    record_batch::RecordBatch,
};
use std::result::Result;

use crate::{
    graph::{EdgeIndex, Graph, GraphId, NodeIndex, NodeRef},
    traversal::Transition,
    value::{Value, arrow_value::ColumnReader},
};

mod sealed {
    pub trait FieldValue {}
}

/// Primitive value supported by pre-bound node and edge fields.
///
/// This trait is sealed; rxgraph implements it for `bool`, `u64`, `i64`, and
/// `f64`. Binding is exact and does not perform the coercions used by the
/// name-based [`EdgeCtx`] getters.
pub trait FieldValue: sealed::FieldValue + Copy + Send + Sync + 'static {
    #[doc(hidden)]
    type Array: Array + Clone + Send + Sync + 'static;

    #[doc(hidden)]
    fn downcast(array: &dyn Array) -> Option<&Self::Array>;

    #[doc(hidden)]
    fn read(array: &Self::Array, row: usize) -> Self;
}

macro_rules! field_value {
    ($value:ty, $array:ty) => {
        impl sealed::FieldValue for $value {}

        impl FieldValue for $value {
            type Array = $array;

            #[inline]
            fn downcast(array: &dyn Array) -> Option<&Self::Array> {
                array.as_any().downcast_ref()
            }

            #[inline]
            fn read(array: &Self::Array, row: usize) -> Self {
                array.value(row)
            }
        }
    };
}

field_value!(bool, BooleanArray);
field_value!(u64, UInt64Array);
field_value!(i64, Int64Array);
field_value!(f64, Float64Array);

#[derive(Clone)]
struct BoundField<T: FieldValue> {
    array: T::Array,
    owner: usize,
}

impl<T: FieldValue> BoundField<T> {
    fn bind(batch: &RecordBatch, name: &str) -> AnyResult<Self> {
        let column = batch
            .column_by_name(name)
            .with_context(|| format!("column {name:?} is missing"))?;
        let array = T::downcast(column.as_ref())
            .with_context(|| {
                format!(
                    "column {name:?} has type {:?}, expected {}",
                    column.data_type(),
                    std::any::type_name::<T>()
                )
            })?
            .clone();
        Ok(Self {
            array,
            owner: batch.schema_ref() as *const _ as usize,
        })
    }

    #[inline]
    fn read(&self, batch: &RecordBatch, row: usize) -> Option<T> {
        debug_assert_eq!(self.owner, batch.schema_ref() as *const _ as usize);
        if self.array.is_null(row) {
            None
        } else {
            Some(T::read(&self.array, row))
        }
    }
}

/// A primitive node payload column bound once for zero-lookup hot-path reads.
///
/// This is a snapshot of the current payload array.
#[derive(Clone)]
pub struct NodeField<T: FieldValue>(BoundField<T>);

/// A primitive edge payload column bound once for zero-lookup hot-path reads.
///
/// This is a snapshot of the current payload array.
#[derive(Clone)]
pub struct EdgeField<T: FieldValue>(BoundField<T>);

impl Graph {
    /// Binds an exact primitive node payload column for native kernel use.
    pub fn node_field<T: FieldValue>(&self, name: &str) -> Result<NodeField<T>, crate::GraphError> {
        Ok(NodeField(BoundField::bind(self.repo.node_batch(), name)?))
    }

    /// Binds an exact primitive edge payload column for native kernel use.
    pub fn edge_field<T: FieldValue>(&self, name: &str) -> Result<EdgeField<T>, crate::GraphError> {
        Ok(EdgeField(BoundField::bind(self.repo.edge_batch(), name)?))
    }
}

/// Memoizes [`ColumnReader`]s bound per payload column for a single search.
///
/// Binding a reader downcasts and clones the typed Arrow array; doing it once
/// per `(batch, column)` and reusing the (cheap, Arc-backed) clone avoids
/// repeating that work on every edge in a hot loop.
///
/// Node and edge payloads live in distinct batches that never change during a
/// search (the search borrows `&self`), so caching by column name is safe.
///
/// Not `Sync`: the interior `RefCell`s mean one cache must never be shared
/// across threads. Parallel evaluators create a fresh cache per worker/fold so
/// each stays single-threaded.
pub(crate) struct PayloadCache {
    node: RefCell<HashMap<String, ColumnReader>>,
    edge: RefCell<HashMap<String, ColumnReader>>,
}

impl PayloadCache {
    /// An empty cache for one search run (or one parallel worker).
    pub(crate) fn new() -> Self {
        Self {
            node: RefCell::new(HashMap::new()),
            edge: RefCell::new(HashMap::new()),
        }
    }

    fn node_value(&self, batch: &RecordBatch, col: &str, row: usize) -> AnyResult<Value> {
        Self::value(&self.node, batch, col, row)
    }

    fn edge_value(&self, batch: &RecordBatch, col: &str, row: usize) -> AnyResult<Value> {
        Self::value(&self.edge, batch, col, row)
    }

    fn edge_u64(&self, batch: &RecordBatch, col: &str, row: usize) -> AnyResult<Option<u64>> {
        Self::read(&self.edge, batch, col, |reader| match reader {
            ColumnReader::U64(array) => Ok((!array.is_null(row)).then(|| array.value(row))),
            reader => as_u64(reader.value(row)?),
        })
    }

    /// Read through the cached reader in place so a hit avoids cloning Arrow arrays.
    fn value(
        map: &RefCell<HashMap<String, ColumnReader>>,
        batch: &RecordBatch,
        col: &str,
        row: usize,
    ) -> AnyResult<Value> {
        Self::read(map, batch, col, |reader| reader.value(row))
    }

    fn read<T>(
        map: &RefCell<HashMap<String, ColumnReader>>,
        batch: &RecordBatch,
        col: &str,
        read: impl FnOnce(&ColumnReader) -> AnyResult<T>,
    ) -> AnyResult<T> {
        if let Some(reader) = map.borrow().get(col) {
            return read(reader);
        }
        let reader = ColumnReader::bind(batch, col)?;
        let result = read(&reader);
        map.borrow_mut().insert(col.to_string(), reader);
        result
    }
}

/// A native traversal predicate/state machine.
///
/// Implementors decide edge acceptance, state evolution, and stopping. The
/// associated [`State`](Kernel::State) is carried through the search and
/// returned directly to Rust callers.
pub trait Kernel {
    /// Per-path state carried along each path.
    type State: Clone;

    /// Initial state for a path that begins at `start`.
    fn initial_state(
        &self,
        graph: &Graph,
        start: NodeIndex,
    ) -> Result<Self::State, crate::GraphError>;

    /// Evaluates edge acceptance, child state, and completion in one call.
    fn transition(
        &self,
        cx: &EdgeCtx<'_, Self::State>,
    ) -> Result<Transition<Self::State>, crate::GraphError>;

    /// Conservatively narrows possible ending nodes for a path prefix.
    /// `None` supplies no additional bound; an empty slice rules out the prefix.
    /// Every node at which this prefix or a continuation could yield or complete must
    /// remain in the bound. Returned bounds are intersected per path. The hook
    /// must be deterministic and must not rely on its call count or side effects.
    /// The engine may skip transitions on ruled-out prefixes, including their errors.
    /// IDs are internal node IDs for this graph. A borrowed slice can reuse a
    /// precomputed target set without allocating or resolving external IDs.
    fn possible_targets<'a>(
        &'a self,
        _cx: &super::targets::TargetCtx<'_, Self::State>,
    ) -> Result<Option<Cow<'a, [NodeIndex]>>, crate::GraphError> {
        Ok(None)
    }

    /// Whether target bounds can be refined using the child state. Returning
    /// false skips the post-transition edge hook; start hooks are unchanged.
    fn targets_depend_on_child_state(&self) -> bool {
        true
    }
}

/// Per-edge context passed to a [`Kernel`].
///
/// Holds the current edge `(src)-[edge]->(dest)` and the relevant per-path
/// state. Typed getters read node/edge Arrow payload columns by internal row
/// id.
pub struct EdgeCtx<'a, S> {
    graph: &'a Graph,
    src: NodeIndex,
    dest: NodeIndex,
    edge: EdgeIndex,
    depth: usize,
    state: &'a S,
    cache: &'a PayloadCache,
}

impl<'a, S> EdgeCtx<'a, S> {
    /// Builds a context for the candidate edge `(src)-[edge]->(dest)`.
    ///
    /// `cache` is borrowed (not owned) so its bound readers persist across all
    /// edges of a search rather than being rebuilt per [`EdgeCtx`].
    pub(crate) fn new(
        graph: &'a Graph,
        candidate: super::engine::Candidate,
        state: &'a S,
        cache: &'a PayloadCache,
    ) -> Self {
        Self {
            graph,
            src: candidate.src,
            dest: candidate.dest,
            edge: candidate.edge,
            depth: candidate.depth,
            state,
            cache,
        }
    }

    /// The graph being traversed.
    pub fn graph(&self) -> &'a Graph {
        self.graph
    }

    /// Check whether a node can reach a named group in a reusable index.
    pub fn reaches<'id>(
        &self,
        index: &crate::graph::ReachIndex,
        group: u32,
        node: impl Into<NodeRef<'id>>,
    ) -> Result<bool, crate::GraphError> {
        index.reaches(self.graph, group, node)
    }

    /// Graph-local index of the source node.
    pub fn src_index(&self) -> NodeIndex {
        self.src
    }

    /// Graph-local index of the destination node.
    pub fn dest_index(&self) -> NodeIndex {
        self.dest
    }

    /// Graph-local index of the current edge.
    pub fn edge_index(&self) -> EdgeIndex {
        self.edge
    }

    /// Source node payload.
    pub fn src(&self) -> Result<super::ArrowRow<'_>, crate::GraphError> {
        self.graph.node_at(self.src)
    }

    /// Destination node payload.
    pub fn dest(&self) -> Result<super::ArrowRow<'_>, crate::GraphError> {
        self.graph.node_at(self.dest)
    }

    /// Current edge payload.
    pub fn edge(&self) -> Result<super::ArrowRow<'_>, crate::GraphError> {
        self.graph.edge_at(self.edge)
    }

    /// Depth of the destination in this candidate path; the start is depth zero.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// The per-path state.
    pub fn state(&self) -> &S {
        self.state
    }

    /// Reads a pre-bound field from the source node.
    #[inline]
    pub fn src_field<T: FieldValue>(&self, field: &NodeField<T>) -> Option<T> {
        field
            .0
            .read(self.graph.repo.node_batch(), usize::from(self.src))
    }

    /// Reads a pre-bound field from the destination node.
    #[inline]
    pub fn dest_field<T: FieldValue>(&self, field: &NodeField<T>) -> Option<T> {
        field
            .0
            .read(self.graph.repo.node_batch(), usize::from(self.dest))
    }

    /// Reads a pre-bound field from the current edge.
    #[inline]
    pub fn edge_field<T: FieldValue>(&self, field: &EdgeField<T>) -> Option<T> {
        field
            .0
            .read(self.graph.repo.edge_batch(), usize::from(self.edge))
    }

    /// External id of the source node, if present.
    pub fn src_id(&self) -> Option<GraphId<'a>> {
        self.graph.repo.external_node(self.src)
    }

    /// External id of the destination node, if present.
    pub fn dest_id(&self) -> Option<GraphId<'a>> {
        self.graph.repo.external_node(self.dest)
    }

    /// External id of the current edge, if present.
    pub fn edge_id(&self) -> Option<GraphId<'a>> {
        self.graph.repo.external_edge(self.edge)
    }

    /// Reads node payload column `col` for the source node.
    pub fn src_value(&self, col: &str) -> Result<Value, crate::GraphError> {
        self.cache
            .node_value(self.graph.repo.node_batch(), col, usize::from(self.src))
            .map_err(Into::into)
    }

    /// Reads node payload column `col` for the destination node.
    pub fn dest_value(&self, col: &str) -> Result<Value, crate::GraphError> {
        self.cache
            .node_value(self.graph.repo.node_batch(), col, usize::from(self.dest))
            .map_err(Into::into)
    }

    /// Reads edge payload column `col` for the current edge.
    pub fn edge_value(&self, col: &str) -> Result<Value, crate::GraphError> {
        self.cache
            .edge_value(self.graph.repo.edge_batch(), col, usize::from(self.edge))
            .map_err(Into::into)
    }

    /// Edge payload `col` as `u64`.
    ///
    /// Coerces from integer/float when lossless; `Ok(None)` if null. Errors on
    /// negative or non-integral values.
    pub fn edge_u64(&self, col: &str) -> Result<Option<u64>, crate::GraphError> {
        self.cache
            .edge_u64(self.graph.repo.edge_batch(), col, usize::from(self.edge))
            .map_err(Into::into)
    }
}

/// Coerces a [`Value`] to `u64` with SAFE (error-on-loss) semantics.
///
/// Accepts `U64` directly, non-negative `I64`, and integral non-negative `F64`
/// within `u64` range. `Null` yields `Ok(None)`. The `fract() == 0.0` integral
/// check is an intentional exact float comparison (guarded by `is_finite`).
#[allow(clippy::float_cmp)]
fn as_u64(value: Value) -> AnyResult<Option<u64>> {
    match value {
        Value::Null => Ok(None),
        Value::U64(v) => Ok(Some(v)),
        Value::I64(v) => {
            if v >= 0 {
                Ok(Some(v as u64))
            } else {
                anyhow::bail!("cannot read negative value {v} as u64")
            }
        }
        Value::F64(v) => {
            if v.is_finite() && v.fract() == 0.0 && v >= 0.0 && v <= u64::MAX as f64 {
                Ok(Some(v as u64))
            } else {
                anyhow::bail!("cannot read f64 {v} as u64 without loss")
            }
        }
        other => anyhow::bail!("expected an integer value, got {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::{
        array::{ArrayRef, BooleanArray, RecordBatch, UInt64Array},
        datatypes::{DataType, Field, Schema},
    };

    use super::{PayloadCache, as_u64};
    use crate::{Graph, value::Value};

    fn field_graph() -> Graph {
        let nodes = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::UInt64, false),
                Field::new("score", DataType::UInt64, true),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![0, 1])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![Some(7), None])),
            ],
        )
        .unwrap();
        let edges = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::UInt64, false),
                Field::new("src", DataType::UInt64, false),
                Field::new("dest", DataType::UInt64, false),
                Field::new("allowed", DataType::Boolean, true),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![0])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![0])),
                Arc::new(UInt64Array::from(vec![1])),
                Arc::new(BooleanArray::from(vec![Some(true)])),
            ],
        )
        .unwrap();
        Graph::from_arrow(nodes, edges).unwrap()
    }

    #[test]
    fn as_u64_coercion() {
        assert_eq!(as_u64(Value::U64(5)).unwrap(), Some(5));
        assert_eq!(as_u64(Value::I64(5)).unwrap(), Some(5));
        assert!(as_u64(Value::I64(-1)).is_err());
        assert_eq!(as_u64(Value::F64(3.0)).unwrap(), Some(3));
        assert!(as_u64(Value::F64(3.5)).is_err());
        assert!(as_u64(Value::F64(-1.0)).is_err());
        assert_eq!(as_u64(Value::Null).unwrap(), None);
        assert!(as_u64(Value::Bool(true)).is_err());
    }

    #[test]
    fn cached_u64_reads_preserve_nulls_coercion_and_errors() {
        use arrow::array::{Float64Array, Int64Array};
        let batch = RecordBatch::try_from_iter(vec![
            (
                "u",
                Arc::new(UInt64Array::from(vec![Some(7), None])) as ArrayRef,
            ),
            ("i", Arc::new(Int64Array::from(vec![Some(5), Some(-1)]))),
            (
                "f",
                Arc::new(Float64Array::from(vec![Some(3.0), Some(3.5)])),
            ),
            ("b", Arc::new(BooleanArray::from(vec![Some(true), None]))),
        ])
        .unwrap();
        let cache = PayloadCache::new();
        for _ in 0..2 {
            assert_eq!(cache.edge_u64(&batch, "u", 0).unwrap(), Some(7));
            assert_eq!(cache.edge_u64(&batch, "u", 1).unwrap(), None);
            assert_eq!(cache.edge_u64(&batch, "i", 0).unwrap(), Some(5));
            assert!(cache.edge_u64(&batch, "i", 1).is_err());
            assert_eq!(cache.edge_u64(&batch, "f", 0).unwrap(), Some(3));
            assert!(cache.edge_u64(&batch, "f", 1).is_err());
            assert!(cache.edge_u64(&batch, "b", 0).is_err());
            assert!(cache.edge_u64(&batch, "missing", 0).is_err());
        }
    }

    #[test]
    fn bound_fields_read_exact_types_and_nulls() {
        let graph = field_graph();
        let score = graph.node_field::<u64>("score").unwrap();
        let allowed = graph.edge_field::<bool>("allowed").unwrap();

        assert_eq!(score.0.read(graph.repo.node_batch(), 0), Some(7));
        assert_eq!(score.0.read(graph.repo.node_batch(), 1), None);
        assert_eq!(allowed.0.read(graph.repo.edge_batch(), 0), Some(true));
        assert!(graph.edge_field::<u64>("allowed").is_err());
        assert!(graph.edge_field::<bool>("missing").is_err());
    }
}
