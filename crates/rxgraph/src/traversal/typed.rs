//! Typed native traversal support.
//!
//! This layer keeps the user-facing native payload contract small:
//! implement `TryFrom<ArrowRow<'_>, Error = crate::GraphError>` for node/edge structs, then implement
//! [`TypedKernel`] over those structs. Stores may batch/projection-read however
//! they want before calling `TryFrom` per row.

use std::result::Result;
use std::{
    any::{Any, TypeId},
    cell::RefCell,
    collections::HashMap,
    fs::File,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};

use anyhow::{Context, Result as AnyResult, bail};
use arrow::{
    array::{
        Array, ArrayRef, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array,
        Int32Array, Int64Array, LargeListArray, LargeStringArray, ListArray, RecordBatch,
        StringArray, StringViewArray, StructArray, UInt8Array, UInt16Array, UInt32Array,
        UInt64Array,
    },
    datatypes::{DataType, Field, FieldRef, Schema, SchemaRef},
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;

use crate::{
    graph::{EdgeId, Graph, NodeId},
    traversal::{
        SearchOptions, SearchStats, TargetOptions,
        engine::RunConfig,
        native::{self, GraphStore, InMemoryPayloads, Native},
        ownership::Owner,
        stream::SearchCursor,
        timeout::Deadline,
    },
    value::{StateRow, Value, arrow_value},
};

/// A projected Arrow row handed to `TryFrom<ArrowRow<'_>>`.
pub struct ArrowRow<'a> {
    batch: &'a RecordBatch,
    row: usize,
}

impl std::fmt::Debug for ArrowRow<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut map = f.debug_map();
        for (field, column) in self
            .batch
            .schema_ref()
            .fields()
            .iter()
            .zip(self.batch.columns())
        {
            let value = arrow::util::display::array_value_to_string(column.as_ref(), self.row)
                .unwrap_or_else(|error| format!("<error: {error}>"));
            map.entry(&field.name(), &value);
        }
        map.finish()
    }
}

// Row and struct views expose the same typed field reads. The lookup remains
// statically dispatched, and each view retains its own missing-field behavior.
macro_rules! field_accessors {
    ($lookup:ident) => {
        /// Reads `field` as `u64`, accepting lossless integer coercions.
        pub fn u64(&self, field: &str) -> Result<Option<u64>, crate::GraphError> {
            read_u64(self.$lookup(field)?.as_ref(), self.row, field).map_err(Into::into)
        }

        /// Reads `field` as `i64`, accepting lossless integer coercions.
        pub fn i64(&self, field: &str) -> Result<Option<i64>, crate::GraphError> {
            read_i64(self.$lookup(field)?.as_ref(), self.row, field).map_err(Into::into)
        }

        /// Reads `field` as `f64`.
        pub fn f64(&self, field: &str) -> Result<Option<f64>, crate::GraphError> {
            read_f64(self.$lookup(field)?.as_ref(), self.row, field).map_err(Into::into)
        }

        /// Reads `field` as `bool`.
        pub fn bool(&self, field: &str) -> Result<Option<bool>, crate::GraphError> {
            read_bool(self.$lookup(field)?.as_ref(), self.row, field).map_err(Into::into)
        }

        /// Reads `field` as an owned string.
        pub fn string(&self, field: &str) -> Result<Option<String>, crate::GraphError> {
            read_string(self.$lookup(field)?.as_ref(), self.row, field).map_err(Into::into)
        }

        /// Reads `field` as a value, including nested list and struct values.
        pub fn value(&self, field: &str) -> Result<Value, crate::GraphError> {
            arrow_value::array_row_to_value(self.$lookup(field)?.as_ref(), self.row)
                .map_err(Into::into)
        }

        /// Reads `field` as a list value.
        pub fn list(&self, field: &str) -> Result<Option<Vec<Value>>, crate::GraphError> {
            self.value(field)?.into_list()
        }

        /// Reads `field` as a typed Arrow list view.
        pub fn list_items(&self, field: &str) -> Result<Option<ArrowList>, crate::GraphError> {
            read_list(self.$lookup(field)?.as_ref(), self.row, field).map_err(Into::into)
        }

        /// Reads `field` as a struct value, preserving Arrow field order.
        pub fn struct_fields(
            &self,
            field: &str,
        ) -> Result<Option<Vec<(String, Value)>>, crate::GraphError> {
            self.value(field)?.into_struct()
        }

        /// Reads `field` as a typed Arrow struct row view.
        pub fn struct_(&self, field: &str) -> Result<Option<ArrowStruct<'_>>, crate::GraphError> {
            read_struct(self.$lookup(field)?.as_ref(), self.row, field).map_err(Into::into)
        }

        /// Reads `field` as a custom struct decoded from [`ArrowStruct`].
        pub fn struct_as<T>(&self, field: &str) -> Result<Option<T>, crate::GraphError>
        where
            T: for<'row> TryFrom<ArrowStruct<'row>, Error = crate::GraphError>,
        {
            self.struct_(field)?.map(T::try_from).transpose()
        }
    };
}

impl<'a> ArrowRow<'a> {
    field_accessors!(column);

    /// Builds a row view over `batch[row]`.
    pub fn new(batch: &'a RecordBatch, row: usize) -> Self {
        Self { batch, row }
    }

    /// Whether `col` exists in this projected batch.
    pub fn has(&self, col: &str) -> bool {
        self.batch.schema_ref().fields().find(col).is_some()
    }

    /// The projected schema, including payload aliases.
    pub fn schema(&self) -> &SchemaRef {
        self.batch.schema_ref()
    }

    /// Reads `col` as `u64`; absent or null columns return `None`.
    pub fn opt_u64(&self, col: &str) -> Result<Option<u64>, crate::GraphError> {
        match self.optional_column(col) {
            Some(array) => read_u64(array.as_ref(), self.row, col).map_err(Into::into),
            None => Ok(None),
        }
    }

    /// Reads `col` as `bool`; absent or null columns return `None`.
    pub fn opt_bool(&self, col: &str) -> Result<Option<bool>, crate::GraphError> {
        match self.optional_column(col) {
            Some(array) => read_bool(array.as_ref(), self.row, col).map_err(Into::into),
            None => Ok(None),
        }
    }

    /// Reads `col` as a string; absent or null columns return `None`.
    pub fn opt_string(&self, col: &str) -> Result<Option<String>, crate::GraphError> {
        match self.optional_column(col) {
            Some(array) => read_string(array.as_ref(), self.row, col).map_err(Into::into),
            None => Ok(None),
        }
    }

    /// Reads `col` as an Arrow list; absent or null columns return `None`.
    pub fn opt_list_items(&self, col: &str) -> Result<Option<ArrowList>, crate::GraphError> {
        match self.optional_column(col) {
            Some(array) => read_list(array.as_ref(), self.row, col).map_err(Into::into),
            None => Ok(None),
        }
    }

    /// Reads `col` as an Arrow struct; absent or null columns return `None`.
    pub fn opt_struct(&self, col: &str) -> Result<Option<ArrowStruct<'_>>, crate::GraphError> {
        match self.optional_column(col) {
            Some(array) => read_struct(array.as_ref(), self.row, col).map_err(Into::into),
            None => Ok(None),
        }
    }

    fn column(&self, col: &str) -> AnyResult<&ArrayRef> {
        let index = self
            .batch
            .schema_ref()
            .index_of(col)
            .with_context(|| format!("missing payload column {col:?}"))?;
        Ok(self.batch.column(index))
    }

    fn optional_column(&self, col: &str) -> Option<&ArrayRef> {
        self.batch
            .schema_ref()
            .fields()
            .find(col)
            .map(|(index, _)| self.batch.column(index))
    }
}

/// A projected Arrow struct row handed to nested native payload decoders.
pub struct ArrowStruct<'a> {
    array: &'a StructArray,
    row: usize,
}

impl<'a> ArrowStruct<'a> {
    field_accessors!(field);

    /// Whether this struct has `field`.
    pub fn has(&self, field: &str) -> bool {
        self.array.fields().find(field).is_some()
    }

    fn field(&self, name: &str) -> AnyResult<&ArrayRef> {
        let index = self
            .array
            .fields()
            .iter()
            .position(|field| field.name() == name)
            .with_context(|| format!("missing struct field {name:?}"))?;
        Ok(&self.array.columns()[index])
    }
}

/// A projected Arrow list value handed to native payload decoders.
pub struct ArrowList {
    array: ArrayRef,
}

impl ArrowList {
    /// Number of items in the list.
    pub fn len(&self) -> usize {
        self.array.len()
    }

    /// Whether the list has no items.
    pub fn is_empty(&self) -> bool {
        self.array.is_empty()
    }

    /// Reads `index` as `u64`, accepting lossless integer coercions.
    pub fn u64(&self, index: usize) -> Result<Option<u64>, crate::GraphError> {
        self.check_index(index)?;
        read_u64(self.array.as_ref(), index, "list item").map_err(Into::into)
    }

    /// Reads `index` as `i64`, accepting lossless integer coercions.
    pub fn i64(&self, index: usize) -> Result<Option<i64>, crate::GraphError> {
        self.check_index(index)?;
        read_i64(self.array.as_ref(), index, "list item").map_err(Into::into)
    }

    /// Reads `index` as `f64`.
    pub fn f64(&self, index: usize) -> Result<Option<f64>, crate::GraphError> {
        self.check_index(index)?;
        read_f64(self.array.as_ref(), index, "list item").map_err(Into::into)
    }

    /// Reads `index` as `bool`.
    pub fn bool(&self, index: usize) -> Result<Option<bool>, crate::GraphError> {
        self.check_index(index)?;
        read_bool(self.array.as_ref(), index, "list item").map_err(Into::into)
    }

    /// Reads `index` as an owned string.
    pub fn string(&self, index: usize) -> Result<Option<String>, crate::GraphError> {
        self.check_index(index)?;
        read_string(self.array.as_ref(), index, "list item").map_err(Into::into)
    }

    /// Reads `index` as a value, including nested list and struct values.
    pub fn value(&self, index: usize) -> Result<Value, crate::GraphError> {
        self.check_index(index)?;
        arrow_value::array_row_to_value(self.array.as_ref(), index).map_err(Into::into)
    }

    /// Reads every list item as a value.
    pub fn values(&self) -> Result<Vec<Value>, crate::GraphError> {
        (0..self.len()).map(|index| self.value(index)).collect()
    }

    /// Reads `index` as a nested typed Arrow list view.
    pub fn list_items(&self, index: usize) -> Result<Option<ArrowList>, crate::GraphError> {
        self.check_index(index)?;
        read_list(self.array.as_ref(), index, "list item").map_err(Into::into)
    }

    /// Reads `index` as a struct value, preserving Arrow field order.
    pub fn struct_fields(
        &self,
        index: usize,
    ) -> Result<Option<Vec<(String, Value)>>, crate::GraphError> {
        self.value(index)?.into_struct()
    }

    /// Reads `index` as a typed Arrow struct row view.
    pub fn struct_(&self, index: usize) -> Result<Option<ArrowStruct<'_>>, crate::GraphError> {
        self.check_index(index)?;
        read_struct(self.array.as_ref(), index, "list item").map_err(Into::into)
    }

    /// Reads `index` as a custom struct decoded from [`ArrowStruct`].
    pub fn struct_as<T>(&self, index: usize) -> Result<Option<T>, crate::GraphError>
    where
        T: for<'row> TryFrom<ArrowStruct<'row>, Error = crate::GraphError>,
    {
        self.struct_(index)?.map(T::try_from).transpose()
    }

    fn check_index(&self, index: usize) -> AnyResult<()> {
        if index >= self.len() {
            bail!(
                "list index {index} out of bounds for list of length {}",
                self.len()
            );
        }
        Ok(())
    }
}

macro_rules! numeric_value {
    ($array:expr, $row:expr, $type:ty) => {
        $array
            .as_any()
            .downcast_ref::<$type>()
            .context(concat!(stringify!($type), " column downcast failed"))?
            .value($row)
    };
}

fn read_u64(array: &dyn Array, row: usize, label: &str) -> AnyResult<Option<u64>> {
    if array.is_null(row) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::UInt8 => numeric_value!(array, row, UInt8Array) as u64,
        DataType::UInt16 => numeric_value!(array, row, UInt16Array) as u64,
        DataType::UInt32 => numeric_value!(array, row, UInt32Array) as u64,
        DataType::UInt64 => numeric_value!(array, row, UInt64Array),
        DataType::Int8 => non_negative_i64(numeric_value!(array, row, Int8Array) as i64)?,
        DataType::Int16 => non_negative_i64(numeric_value!(array, row, Int16Array) as i64)?,
        DataType::Int32 => non_negative_i64(numeric_value!(array, row, Int32Array) as i64)?,
        DataType::Int64 => non_negative_i64(numeric_value!(array, row, Int64Array))?,
        other => bail!("{label:?} must be an integer column, got {other:?}"),
    };
    Ok(Some(value))
}

fn non_negative_i64(value: i64) -> AnyResult<u64> {
    if value < 0 {
        bail!("cannot read negative value {value} as u64");
    }
    Ok(value as u64)
}

fn read_i64(array: &dyn Array, row: usize, label: &str) -> AnyResult<Option<i64>> {
    if array.is_null(row) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::Int8 => numeric_value!(array, row, Int8Array) as i64,
        DataType::Int16 => numeric_value!(array, row, Int16Array) as i64,
        DataType::Int32 => numeric_value!(array, row, Int32Array) as i64,
        DataType::Int64 => numeric_value!(array, row, Int64Array),
        DataType::UInt8 => numeric_value!(array, row, UInt8Array) as i64,
        DataType::UInt16 => numeric_value!(array, row, UInt16Array) as i64,
        DataType::UInt32 => numeric_value!(array, row, UInt32Array) as i64,
        DataType::UInt64 => {
            let value = numeric_value!(array, row, UInt64Array);
            if value > i64::MAX as u64 {
                bail!("cannot read u64 {value} as i64");
            }
            value as i64
        }
        other => bail!("{label:?} must be an integer column, got {other:?}"),
    };
    Ok(Some(value))
}

fn read_f64(array: &dyn Array, row: usize, label: &str) -> AnyResult<Option<f64>> {
    if array.is_null(row) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::Float32 => numeric_value!(array, row, Float32Array) as f64,
        DataType::Float64 => numeric_value!(array, row, Float64Array),
        DataType::Int8 => numeric_value!(array, row, Int8Array) as f64,
        DataType::Int16 => numeric_value!(array, row, Int16Array) as f64,
        DataType::Int32 => numeric_value!(array, row, Int32Array) as f64,
        DataType::Int64 => numeric_value!(array, row, Int64Array) as f64,
        DataType::UInt8 => numeric_value!(array, row, UInt8Array) as f64,
        DataType::UInt16 => numeric_value!(array, row, UInt16Array) as f64,
        DataType::UInt32 => numeric_value!(array, row, UInt32Array) as f64,
        DataType::UInt64 => numeric_value!(array, row, UInt64Array) as f64,
        other => bail!("{label:?} must be numeric, got {other:?}"),
    };
    Ok(Some(value))
}

fn read_bool(array: &dyn Array, row: usize, label: &str) -> AnyResult<Option<bool>> {
    if array.is_null(row) {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Boolean => Ok(Some(
            array
                .as_any()
                .downcast_ref::<BooleanArray>()
                .context("Boolean column downcast failed")?
                .value(row),
        )),
        other => bail!("{label:?} must be Boolean, got {other:?}"),
    }
}

fn read_string(array: &dyn Array, row: usize, label: &str) -> AnyResult<Option<String>> {
    if array.is_null(row) {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Utf8 => Ok(Some(
            array
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Utf8 column downcast failed")?
                .value(row)
                .to_string(),
        )),
        DataType::LargeUtf8 => Ok(Some(
            array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .context("LargeUtf8 column downcast failed")?
                .value(row)
                .to_string(),
        )),
        DataType::Utf8View => Ok(Some(
            array
                .as_any()
                .downcast_ref::<StringViewArray>()
                .context("Utf8View column downcast failed")?
                .value(row)
                .to_string(),
        )),
        other => bail!("{label:?} must be Utf8, got {other:?}"),
    }
}

fn read_list(array: &dyn Array, row: usize, label: &str) -> AnyResult<Option<ArrowList>> {
    if array.is_null(row) {
        return Ok(None);
    }
    if let Some(array) = array.as_any().downcast_ref::<ListArray>() {
        return Ok(Some(ArrowList {
            array: array.value(row),
        }));
    }
    if let Some(array) = array.as_any().downcast_ref::<LargeListArray>() {
        return Ok(Some(ArrowList {
            array: array.value(row),
        }));
    }
    bail!(
        "{label:?} must be List/LargeList, got {:?}",
        array.data_type()
    )
}

fn read_struct<'a>(
    array: &'a dyn Array,
    row: usize,
    label: &str,
) -> AnyResult<Option<ArrowStruct<'a>>> {
    if array.is_null(row) {
        return Ok(None);
    }
    if let Some(array) = array.as_any().downcast_ref::<StructArray>() {
        return Ok(Some(ArrowStruct { array, row }));
    }
    bail!("{label:?} must be Struct, got {:?}", array.data_type())
}

impl TryFrom<ArrowRow<'_>> for () {
    type Error = crate::GraphError;

    fn try_from(_row: ArrowRow<'_>) -> Result<Self, Self::Error> {
        Ok(())
    }
}

/// One source payload column and the name exposed to `TryFrom<ArrowRow<'_>>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PayloadField {
    pub source: String,
    pub alias: String,
}

impl PayloadField {
    pub fn new(source: impl Into<String>) -> Self {
        let source = source.into();
        Self {
            alias: source.clone(),
            source,
        }
    }

    pub fn aliased(source: impl Into<String>, alias: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            alias: alias.into(),
        }
    }
}

/// Payload columns decoded for a native kernel exposed to Python.
pub trait TypedKernel:
    native::Kernel<
        Node: for<'row> TryFrom<ArrowRow<'row>, Error = crate::GraphError>,
        Edge: for<'row> TryFrom<ArrowRow<'row>, Error = crate::GraphError>,
    > + Clone
{
    fn node_fields(&self) -> Vec<PayloadField> {
        Vec::new()
    }

    fn edge_fields(&self) -> Vec<PayloadField> {
        Vec::new()
    }
}

#[derive(Clone)]
struct KernelAdapter<K>(K);

impl<K: TypedKernel> native::Kernel for KernelAdapter<K> {
    type Node = K::Node;
    type Edge = K::Edge;
    type State = K::State;
    type Error = K::Error;

    fn initial_state(
        &self,
        cx: &native::StartCtx<'_, Self::Node, Self::Edge>,
    ) -> Result<Self::State, Self::Error> {
        self.0.initial_state(cx)
    }

    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, Self::Node, Self::Edge, Self::State>,
    ) -> Result<crate::Transition<Self::State>, Self::Error> {
        self.0.transition(cx)
    }

    fn possible_targets<'a>(
        &'a self,
        cx: &native::TargetCtx<'a, Self::Node, Self::Edge, Self::State>,
    ) -> Result<Option<std::borrow::Cow<'a, [NodeId]>>, Self::Error> {
        self.0.possible_targets(cx)
    }

    fn targets_depend_on_child_state(&self) -> bool {
        self.0.targets_depend_on_child_state()
    }
}

/// Owned path result used by file-backed native kernels.
#[derive(Debug)]
pub struct OwnedSearchResult {
    pub paths: Vec<OwnedGraphPath>,
    pub stats: SearchStats,
}

#[derive(Debug)]
pub struct OwnedGraphPath {
    pub nodes: Vec<NodeId>,
    pub edges: Vec<EdgeId>,
    pub state: StateRow,
    pub intermediate_states: Option<Vec<StateRow>>,
}

#[derive(Default)]
pub struct TypedPayloadCache {
    entries: RefCell<HashMap<TypedCacheKey, Box<dyn Any>>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TypedCacheKey {
    node_type: TypeId,
    edge_type: TypeId,
    node_fields: Vec<PayloadField>,
    edge_fields: Vec<PayloadField>,
}

type PayloadSlot<N, E> = Arc<OnceLock<Arc<InMemoryPayloads<N, E>>>>;

impl TypedPayloadCache {
    fn payloads<K>(
        &self,
        graph: &Graph,
        kernel: &K,
        run: &RunConfig,
    ) -> AnyResult<Arc<InMemoryPayloads<K::Node, K::Edge>>>
    where
        K: TypedKernel + 'static,
        K::Node: Send + 'static,
        K::Edge: Send + 'static,
    {
        let slot = self.payload_slot(kernel)?;
        cached_payloads(&slot, graph, kernel, run.deadline, run.parallel)
    }

    fn payload_slot<K>(&self, kernel: &K) -> AnyResult<PayloadSlot<K::Node, K::Edge>>
    where
        K: TypedKernel + 'static,
        K::Node: 'static,
        K::Edge: 'static,
    {
        let node_fields = kernel.node_fields();
        let edge_fields = kernel.edge_fields();
        let key = TypedCacheKey {
            node_type: TypeId::of::<K::Node>(),
            edge_type: TypeId::of::<K::Edge>(),
            node_fields,
            edge_fields,
        };

        if let Some(existing) = self.entries.borrow().get(&key) {
            let payloads = existing
                .downcast_ref::<PayloadSlot<K::Node, K::Edge>>()
                .context("typed payload cache stored an unexpected payload type")?;
            return Ok(Arc::clone(payloads));
        }

        let payloads: PayloadSlot<K::Node, K::Edge> = Arc::new(OnceLock::new());
        self.entries
            .borrow_mut()
            .insert(key, Box::new(Arc::clone(&payloads)));
        Ok(payloads)
    }
}

fn cached_payloads<K: TypedKernel>(
    slot: &PayloadSlot<K::Node, K::Edge>,
    graph: &Graph,
    kernel: &K,
    deadline: Deadline,
    parallel: bool,
) -> AnyResult<Arc<InMemoryPayloads<K::Node, K::Edge>>>
where
    K::Node: Send,
    K::Edge: Send,
{
    deadline.check()?;
    if let Some(payloads) = slot.get() {
        return Ok(Arc::clone(payloads));
    }
    let node_batch = project_batch(graph.node_payloads(), &kernel.node_fields())?;
    let edge_batch = project_batch(graph.edge_payloads(), &kernel.edge_fields())?;
    let payloads = Arc::new(InMemoryPayloads {
        nodes: decode_all::<K::Node>(&node_batch, deadline, parallel)?,
        edges: decode_all::<K::Edge>(&edge_batch, deadline, parallel)?,
        node_index: None,
        edge_index: None,
    });
    Ok(Arc::clone(slot.get_or_init(|| payloads)))
}

pub(crate) fn run_typed_eager<K>(
    graph: &Graph,
    kernel: K,
    run: SearchOptions,
) -> AnyResult<OwnedSearchResult>
where
    K: TypedKernel + Sync,
    K::Node: Send + Sync,
    K::Edge: Send + Sync,
    K::State: serde::Serialize + Send + Sync,
{
    let (run, optimizations) = run.start();
    run.deadline.check()?;
    let node_batch = project_batch(graph.node_payloads(), &kernel.node_fields())?;
    let edge_batch = project_batch(graph.edge_payloads(), &kernel.edge_fields())?;
    let nodes = decode_all::<K::Node>(&node_batch, run.deadline, run.parallel)?;
    let edges = decode_all::<K::Edge>(&edge_batch, run.deadline, run.parallel)?;
    run_typed_payloads(graph, kernel, &nodes, &edges, run, optimizations)
}

pub(crate) fn run_typed_eager_cached<K>(
    graph: &Graph,
    cache: &TypedPayloadCache,
    kernel: K,
    run: SearchOptions,
) -> AnyResult<OwnedSearchResult>
where
    K: TypedKernel + Sync + 'static,
    K::Node: Send + Sync + 'static,
    K::Edge: Send + Sync + 'static,
    K::State: serde::Serialize + Send + Sync,
{
    let (run, optimizations) = run.start();
    let payloads = cache.payloads(graph, &kernel, &run)?;
    run_typed_payloads(
        graph,
        kernel,
        &payloads.nodes,
        &payloads.edges,
        run,
        optimizations,
    )
}

fn run_typed_payloads<K>(
    graph: &Graph,
    kernel: K,
    nodes: &[K::Node],
    edges: &[K::Edge],
    run: RunConfig,
    optimizations: Option<TargetOptions>,
) -> AnyResult<OwnedSearchResult>
where
    K: TypedKernel + Sync,
    K::Node: Send + Sync,
    K::Edge: Send + Sync,
    K::State: serde::Serialize + Send + Sync,
{
    let store = graph.with_store((nodes, edges))?;
    search_owned(&store, &KernelAdapter(kernel), run, optimizations)
}

fn search_owned<K, G>(
    store: &G,
    kernel: &K,
    run: RunConfig,
    optimizations: Option<TargetOptions>,
) -> AnyResult<OwnedSearchResult>
where
    K: native::Kernel + Sync,
    K::State: serde::Serialize + Send + Sync,
    G: TypedStore<Node = K::Node, Edge = K::Edge> + Sync,
{
    let adapter = native::NativeSearchAdapter {
        store,
        kernel,
        materialize: materialize_owned::<G, K::State>,
        materialize_target: materialize_owned_target::<G, K::State>,
    };
    let result = super::targets::search(adapter, run, optimizations)?;
    let mut stats = result.stats;
    store.update_stats(&mut stats);
    Ok(OwnedSearchResult {
        paths: result.paths,
        stats,
    })
}

trait TypedStore: native::GraphStore {
    const LOAD_PATH_PAYLOADS: bool;
}

trait PluginPayloads: GraphStore {
    const LOAD_PATH_PAYLOADS: bool = false;
}

impl<N, E> PluginPayloads for (&[N], &[E]) {}
impl<N, E> PluginPayloads for Arc<InMemoryPayloads<N, E>> {}

impl<P: PluginPayloads> TypedStore for Graph<Native<'_, P>> {
    const LOAD_PATH_PAYLOADS: bool = P::LOAD_PATH_PAYLOADS;
}

/// Project directly from traversal state, avoiding intermediate typed path/state copies.
fn materialize_owned<G: TypedStore, S: serde::Serialize>(
    store: &G,
    path: &super::engine::PathView<S>,
    intermediate_states: bool,
) -> AnyResult<OwnedGraphPath> {
    materialize_owned_projected(store, path, intermediate_states, |s| s)
}

fn materialize_owned_target<G: TypedStore, S: serde::Serialize>(
    store: &G,
    path: &super::engine::PathView<super::targets::TargetState<S>>,
    intermediate_states: bool,
) -> AnyResult<OwnedGraphPath> {
    materialize_owned_projected(store, path, intermediate_states, |s| {
        s.state.as_ref().expect("requested state retained")
    })
}

fn materialize_owned_projected<G: TypedStore, S: serde::Serialize, T>(
    store: &G,
    path: &super::engine::PathView<T>,
    intermediate_states: bool,
    project: impl Fn(&T) -> &S,
) -> AnyResult<OwnedGraphPath> {
    let state = super::registry::encode_state(project(path.state()))?;
    let mut history = intermediate_states.then(|| Vec::with_capacity(path.depth() + 1));
    let (nodes, edges) = owned_path_ids(store, path, |entry| {
        if let Some(history) = &mut history {
            history.push(super::registry::encode_state(project(entry.state()))?);
        }
        Ok(())
    })?;
    if let Some(history) = &mut history {
        history.reverse();
    }
    Ok(OwnedGraphPath {
        nodes,
        edges,
        state,
        intermediate_states: history,
    })
}

fn owned_path_ids<G: TypedStore, T>(
    store: &G,
    path: &super::engine::PathView<T>,
    mut capture: impl FnMut(&super::engine::PathNodeView<T>) -> AnyResult<()>,
) -> AnyResult<(Vec<NodeId>, Vec<EdgeId>)> {
    super::engine::collect_path(path, |entry| {
        if G::LOAD_PATH_PAYLOADS {
            store.node(entry.node.into())?;
        }
        let node = NodeId::from(entry.node);
        let edge = entry
            .incoming_edge
            .map(|edge| -> AnyResult<EdgeId> {
                if G::LOAD_PATH_PAYLOADS {
                    store.edge(edge.into())?;
                }
                Ok(edge.into())
            })
            .transpose()?;
        capture(entry)?;
        Ok((node, edge))
    })
}

#[derive(Clone, Debug)]
pub struct ParquetPaths {
    pub nodes: PathBuf,
    pub edges: PathBuf,
}

pub(crate) fn read_parquet_topology(paths: &ParquetPaths) -> AnyResult<(RecordBatch, RecordBatch)> {
    let nodes = read_projected_parquet(&paths.nodes, &[PayloadField::new("id")])?;
    let fields = edge_topology_fields(parquet_schema(&paths.edges)?.as_ref())?;
    let edges = read_projected_parquet(&paths.edges, &fields)?;
    Ok((nodes, edges))
}

pub(crate) fn read_parquet_tables(paths: &ParquetPaths) -> AnyResult<(RecordBatch, RecordBatch)> {
    let nodes = read_projected_parquet(&paths.nodes, &all_parquet_fields(&paths.nodes)?)?;
    let edges = read_projected_parquet(&paths.edges, &edge_table_fields(&paths.edges)?)?;
    Ok((nodes, edges))
}

fn all_parquet_fields(path: &Path) -> AnyResult<Vec<PayloadField>> {
    let schema = parquet_schema(path)?;
    Ok(all_fields(&schema))
}

fn all_fields(schema: &Schema) -> Vec<PayloadField> {
    schema
        .fields()
        .iter()
        .map(|field| PayloadField::new(field.name()))
        .collect()
}

fn edge_table_fields(path: &Path) -> AnyResult<Vec<PayloadField>> {
    let schema = parquet_schema(path)?;
    edge_fields(&schema)
}

fn edge_fields(schema: &Schema) -> AnyResult<Vec<PayloadField>> {
    let src = edge_src_col_from_schema(schema)?;
    let dest = edge_dest_col_from_schema(schema)?;
    let mut fields = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        let name = field.name().as_str();
        if name == src {
            fields.push(PayloadField::aliased(name, "src"));
        } else if name == dest {
            fields.push(PayloadField::aliased(name, "dest"));
        } else if !matches!(name, "src" | "src_id" | "dest" | "dest_id") {
            fields.push(PayloadField::new(name));
        }
    }
    Ok(fields)
}

fn edge_topology_fields(schema: &Schema) -> AnyResult<[PayloadField; 3]> {
    Ok([
        PayloadField::new("id"),
        PayloadField::aliased(edge_src_col_from_schema(schema)?, "src"),
        PayloadField::aliased(edge_dest_col_from_schema(schema)?, "dest"),
    ])
}

fn edge_src_col_from_schema(schema: &Schema) -> AnyResult<&'static str> {
    if schema.index_of("src_id").is_ok() {
        Ok("src_id")
    } else if schema.index_of("src").is_ok() {
        Ok("src")
    } else {
        bail!("edges parquet must contain 'src_id' or 'src'")
    }
}

fn edge_dest_col_from_schema(schema: &Schema) -> AnyResult<&'static str> {
    if schema.index_of("dest_id").is_ok() {
        Ok("dest_id")
    } else if schema.index_of("dest").is_ok() {
        Ok("dest")
    } else {
        bail!("edges parquet must contain 'dest_id' or 'dest'")
    }
}

fn parquet_schema(path: &Path) -> AnyResult<std::sync::Arc<Schema>> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("failed to read parquet metadata from {}", path.display()))?;
    Ok(builder.schema().clone())
}

fn decode_all<T>(batch: &RecordBatch, deadline: Deadline, parallel: bool) -> AnyResult<Vec<T>>
where
    T: for<'row> TryFrom<ArrowRow<'row>, Error = crate::GraphError> + Send,
{
    const MIN_ROWS_PER_JOB: usize = 8_192;
    let rows = 0..batch.num_rows();
    let decode = |row| {
        deadline.check_every(row)?;
        T::try_from(ArrowRow::new(batch, row)).map_err(anyhow::Error::from)
    };
    if parallel && rows.len() >= 2 * MIN_ROWS_PER_JOB && rayon::current_num_threads() > 1 {
        rows.into_par_iter()
            .with_min_len(MIN_ROWS_PER_JOB)
            .map(decode)
            .collect()
    } else {
        let mut payloads = Vec::with_capacity(rows.len());
        for row in rows {
            payloads.push(decode(row)?);
        }
        Ok(payloads)
    }
}

fn project_batch(batch: &RecordBatch, fields: &[PayloadField]) -> AnyResult<RecordBatch> {
    if fields.is_empty() {
        return empty_batch(batch.num_rows());
    }
    let mut out_fields = Vec::with_capacity(fields.len());
    let mut columns = Vec::with_capacity(fields.len());
    for field in fields {
        let index = batch
            .schema()
            .index_of(&field.source)
            .with_context(|| format!("missing payload column {:?}", field.source))?;
        let schema = batch.schema();
        let source = schema.field(index);
        out_fields.push(Field::new(
            field.alias.clone(),
            source.data_type().clone(),
            source.is_nullable(),
        ));
        columns.push(batch.column(index).clone());
    }
    RecordBatch::try_new(std::sync::Arc::new(Schema::new(out_fields)), columns)
        .context("failed to project payload batch")
}

fn empty_batch(rows: usize) -> AnyResult<RecordBatch> {
    RecordBatch::try_new_with_options(
        std::sync::Arc::new(Schema::empty()),
        Vec::new(),
        &arrow::record_batch::RecordBatchOptions::new().with_row_count(Some(rows)),
    )
    .context("failed to build empty payload batch")
}

fn read_projected_parquet(path: &Path, fields: &[PayloadField]) -> AnyResult<RecordBatch> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("failed to read parquet metadata from {}", path.display()))?;
    read_projected_parquet_with_builder(path, builder, fields)
}

fn read_projected_parquet_with_builder(
    path: &Path,
    builder: ParquetRecordBatchReaderBuilder<File>,
    fields: &[PayloadField],
) -> AnyResult<RecordBatch> {
    if fields.is_empty() {
        return empty_batch(builder.metadata().file_metadata().num_rows() as usize);
    }

    let schema = builder.schema().clone();
    let indexes = fields
        .iter()
        .map(|field| {
            schema
                .index_of(&field.source)
                .with_context(|| format!("missing parquet column {:?}", field.source))
        })
        .collect::<AnyResult<Vec<_>>>()?;
    let projection = parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), indexes);
    let reader = builder
        .with_projection(projection)
        .build()
        .with_context(|| format!("failed to build parquet reader for {}", path.display()))?;

    let batches = reader.collect::<Result<Vec<_>, _>>()?;
    let batch = concat_batches(&batches)?;
    alias_batch(batch, fields)
}

fn concat_batches(batches: &[RecordBatch]) -> AnyResult<RecordBatch> {
    match batches {
        [] => empty_batch(0),
        [batch] => Ok(batch.clone()),
        _ => {
            let schema = batches[0].schema();
            let columns = (0..schema.fields().len())
                .map(|index| {
                    let arrays = batches
                        .iter()
                        .map(|batch| batch.column(index).as_ref())
                        .collect::<Vec<_>>();
                    arrow::compute::concat(&arrays).context("failed to concatenate parquet batches")
                })
                .collect::<AnyResult<Vec<_>>>()?;
            RecordBatch::try_new(schema.clone(), columns).context("failed to concatenate batches")
        }
    }
}

fn alias_batch(batch: RecordBatch, fields: &[PayloadField]) -> AnyResult<RecordBatch> {
    if fields.is_empty() {
        return Ok(batch);
    }
    let out_fields = batch
        .schema()
        .fields()
        .iter()
        .zip(fields)
        .map(|(source, field)| {
            FieldRef::from(Field::new(
                field.alias.clone(),
                source.data_type().clone(),
                source.is_nullable(),
            ))
        })
        .collect::<Vec<_>>();
    RecordBatch::try_new(Schema::new(out_fields).into(), batch.columns().to_vec())
        .context("failed to alias parquet batch")
}

struct TypedStream<K: TypedKernel, G> {
    store: G,
    kernel: KernelAdapter<K>,
    cursor: SearchCursor<K::State, ()>,
}

impl<K, G> super::NativeBatchStream for TypedStream<K, G>
where
    K: TypedKernel + Send + Sync + 'static,
    K::State: serde::Serialize + Send + Sync,
    G: TypedStore<Node = K::Node, Edge = K::Edge> + Send + Sync,
{
    fn next_batch(&mut self, size: usize) -> Result<Option<OwnedSearchResult>, crate::GraphError> {
        let paths = self.cursor.next_batch(
            native::NativeSearchAdapter {
                store: &self.store,
                kernel: &self.kernel,
                materialize: materialize_owned::<G, K::State>,
                materialize_target: materialize_owned_target::<G, K::State>,
            },
            size,
        )?;
        Ok(paths.map(|paths| OwnedSearchResult {
            paths,
            stats: self.stats(),
        }))
    }

    fn stats(&self) -> SearchStats {
        let mut stats = self.cursor.stats();
        self.store.update_stats(&mut stats);
        stats
    }

    fn close(&mut self) {
        self.cursor.close();
    }
}

pub(crate) fn stream_typed_eager_cached<K>(
    graph: Arc<Graph>,
    cache: &TypedPayloadCache,
    kernel: K,
    run: SearchOptions,
) -> AnyResult<Box<dyn super::NativeBatchStream>>
where
    K: TypedKernel + Send + Sync + 'static,
    K::Node: Send + Sync + 'static,
    K::Edge: Send + Sync + 'static,
    K::State: serde::Serialize + Send + Sync,
{
    let slot = cache.payload_slot(&kernel)?;
    let (run, optimizations) = run.start();
    let deadline = run.deadline;
    let parallel = run.parallel;
    let cursor = SearchCursor::new(run, optimizations)?;
    Ok(super::stream::deferred(move || {
        let payloads = cached_payloads(&slot, &graph, &kernel, deadline, parallel)?;
        let store = Graph::with_native(Owner::Shared(graph), payloads);
        Ok(super::stream::managed(TypedStream {
            store,
            kernel: KernelAdapter(kernel),
            cursor,
        }))
    }))
}
