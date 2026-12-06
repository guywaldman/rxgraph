//! Typed native traversal support.
//!
//! This layer keeps the user-facing native payload contract small:
//! implement `TryFrom<ArrowRow<'_>, Error = anyhow::Error>` for node/edge structs, then implement
//! [`TypedKernel`] over those structs. Stores may batch/projection-read however
//! they want before calling `TryFrom` per row.

use std::{
    any::{Any, TypeId},
    cell::RefCell,
    collections::HashMap,
    fs::File,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use anyhow::{Context, Result, bail};
use arrow::{
    array::{
        Array, ArrayRef, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array,
        Int32Array, Int64Array, LargeListArray, LargeStringArray, ListArray, RecordBatch,
        StringArray, StringViewArray, StructArray, UInt8Array, UInt16Array, UInt32Array,
        UInt64Array,
    },
    datatypes::{DataType, Field, FieldRef, Schema, SchemaRef},
};
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ParquetRecordBatchReaderBuilder, RowSelection,
};
use rayon::prelude::*;

use crate::{
    dsl::{StateRow, Value, arrow_value},
    graph::{EdgeId, Graph, NodeId, OwnedGraphId},
    traversal::{
        SearchOptions, SearchStats, TargetOptions,
        engine::RunConfig,
        native::{self, GraphStore, InMemoryPayloads, PayloadGraph},
        ownership::Owner,
        stream::SearchCursor,
        timeout::Deadline,
    },
};

/// A projected Arrow row handed to `TryFrom<ArrowRow<'_>>`.
pub struct ArrowRow<'a> {
    batch: &'a RecordBatch,
    row: usize,
}

impl<'a> ArrowRow<'a> {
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

    /// Reads `col` as `u64`, accepting lossless integer coercions.
    pub fn u64(&self, col: &str) -> Result<Option<u64>> {
        read_u64(self.column(col)?.as_ref(), self.row, col)
    }

    /// Reads `col` as `u64`; absent or null columns return `None`.
    pub fn opt_u64(&self, col: &str) -> Result<Option<u64>> {
        match self.optional_column(col) {
            Some(array) => read_u64(array.as_ref(), self.row, col),
            None => Ok(None),
        }
    }

    /// Reads `col` as `i64`, accepting lossless integer coercions.
    pub fn i64(&self, col: &str) -> Result<Option<i64>> {
        read_i64(self.column(col)?.as_ref(), self.row, col)
    }

    /// Reads `col` as `f64`.
    pub fn f64(&self, col: &str) -> Result<Option<f64>> {
        read_f64(self.column(col)?.as_ref(), self.row, col)
    }

    /// Reads `col` as `bool`.
    pub fn bool(&self, col: &str) -> Result<Option<bool>> {
        read_bool(self.column(col)?.as_ref(), self.row, col)
    }

    /// Reads `col` as `bool`; absent or null columns return `None`.
    pub fn opt_bool(&self, col: &str) -> Result<Option<bool>> {
        match self.optional_column(col) {
            Some(array) => read_bool(array.as_ref(), self.row, col),
            None => Ok(None),
        }
    }

    /// Reads `col` as an owned string.
    pub fn string(&self, col: &str) -> Result<Option<String>> {
        read_string(self.column(col)?.as_ref(), self.row, col)
    }

    /// Reads `col` as a string; absent or null columns return `None`.
    pub fn opt_string(&self, col: &str) -> Result<Option<String>> {
        match self.optional_column(col) {
            Some(array) => read_string(array.as_ref(), self.row, col),
            None => Ok(None),
        }
    }

    /// Reads `col` as a DSL value, including nested list and struct values.
    pub fn value(&self, col: &str) -> Result<Value> {
        let array = self.column(col)?;
        arrow_value::array_row_to_value(array.as_ref(), self.row)
    }

    /// Reads `col` as a list value.
    pub fn list(&self, col: &str) -> Result<Option<Vec<Value>>> {
        self.value(col)?.into_list()
    }

    /// Reads `col` as a typed Arrow list view.
    pub fn list_items(&self, col: &str) -> Result<Option<ArrowList>> {
        read_list(self.column(col)?.as_ref(), self.row, col)
    }

    /// Reads `col` as an Arrow list; absent or null columns return `None`.
    pub fn opt_list_items(&self, col: &str) -> Result<Option<ArrowList>> {
        match self.optional_column(col) {
            Some(array) => read_list(array.as_ref(), self.row, col),
            None => Ok(None),
        }
    }

    /// Reads `col` as a struct value, preserving Arrow field order.
    pub fn struct_fields(&self, col: &str) -> Result<Option<Vec<(String, Value)>>> {
        self.value(col)?.into_struct()
    }

    /// Reads `col` as a typed Arrow struct row view.
    pub fn struct_(&self, col: &str) -> Result<Option<ArrowStruct<'_>>> {
        read_struct(self.column(col)?.as_ref(), self.row, col)
    }

    /// Reads `col` as an Arrow struct; absent or null columns return `None`.
    pub fn opt_struct(&self, col: &str) -> Result<Option<ArrowStruct<'_>>> {
        match self.optional_column(col) {
            Some(array) => read_struct(array.as_ref(), self.row, col),
            None => Ok(None),
        }
    }

    /// Reads `col` as a custom struct decoded from [`ArrowStruct`].
    pub fn struct_as<T>(&self, col: &str) -> Result<Option<T>>
    where
        T: for<'row> TryFrom<ArrowStruct<'row>, Error = anyhow::Error>,
    {
        self.struct_(col)?.map(T::try_from).transpose()
    }

    fn column(&self, col: &str) -> Result<&ArrayRef> {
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
    /// Whether this struct has `field`.
    pub fn has(&self, field: &str) -> bool {
        self.array.fields().find(field).is_some()
    }

    /// Reads `field` as `u64`, accepting lossless integer coercions.
    pub fn u64(&self, field: &str) -> Result<Option<u64>> {
        read_u64(self.field(field)?.as_ref(), self.row, field)
    }

    /// Reads `field` as `i64`, accepting lossless integer coercions.
    pub fn i64(&self, field: &str) -> Result<Option<i64>> {
        read_i64(self.field(field)?.as_ref(), self.row, field)
    }

    /// Reads `field` as `f64`.
    pub fn f64(&self, field: &str) -> Result<Option<f64>> {
        read_f64(self.field(field)?.as_ref(), self.row, field)
    }

    /// Reads `field` as `bool`.
    pub fn bool(&self, field: &str) -> Result<Option<bool>> {
        read_bool(self.field(field)?.as_ref(), self.row, field)
    }

    /// Reads `field` as an owned string.
    pub fn string(&self, field: &str) -> Result<Option<String>> {
        read_string(self.field(field)?.as_ref(), self.row, field)
    }

    /// Reads `field` as a DSL value, including nested list and struct values.
    pub fn value(&self, field: &str) -> Result<Value> {
        arrow_value::array_row_to_value(self.field(field)?.as_ref(), self.row)
    }

    /// Reads `field` as a list value.
    pub fn list(&self, field: &str) -> Result<Option<Vec<Value>>> {
        self.value(field)?.into_list()
    }

    /// Reads `field` as a typed Arrow list view.
    pub fn list_items(&self, field: &str) -> Result<Option<ArrowList>> {
        read_list(self.field(field)?.as_ref(), self.row, field)
    }

    /// Reads `field` as a struct value, preserving Arrow field order.
    pub fn struct_fields(&self, field: &str) -> Result<Option<Vec<(String, Value)>>> {
        self.value(field)?.into_struct()
    }

    /// Reads `field` as a typed Arrow struct row view.
    pub fn struct_(&self, field: &str) -> Result<Option<ArrowStruct<'_>>> {
        read_struct(self.field(field)?.as_ref(), self.row, field)
    }

    /// Reads `field` as a custom struct decoded from [`ArrowStruct`].
    pub fn struct_as<T>(&self, field: &str) -> Result<Option<T>>
    where
        T: for<'row> TryFrom<ArrowStruct<'row>, Error = anyhow::Error>,
    {
        self.struct_(field)?.map(T::try_from).transpose()
    }

    fn field(&self, name: &str) -> Result<&ArrayRef> {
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
    pub fn u64(&self, index: usize) -> Result<Option<u64>> {
        self.check_index(index)?;
        read_u64(self.array.as_ref(), index, "list item")
    }

    /// Reads `index` as `i64`, accepting lossless integer coercions.
    pub fn i64(&self, index: usize) -> Result<Option<i64>> {
        self.check_index(index)?;
        read_i64(self.array.as_ref(), index, "list item")
    }

    /// Reads `index` as `f64`.
    pub fn f64(&self, index: usize) -> Result<Option<f64>> {
        self.check_index(index)?;
        read_f64(self.array.as_ref(), index, "list item")
    }

    /// Reads `index` as `bool`.
    pub fn bool(&self, index: usize) -> Result<Option<bool>> {
        self.check_index(index)?;
        read_bool(self.array.as_ref(), index, "list item")
    }

    /// Reads `index` as an owned string.
    pub fn string(&self, index: usize) -> Result<Option<String>> {
        self.check_index(index)?;
        read_string(self.array.as_ref(), index, "list item")
    }

    /// Reads `index` as a DSL value, including nested list and struct values.
    pub fn value(&self, index: usize) -> Result<Value> {
        self.check_index(index)?;
        arrow_value::array_row_to_value(self.array.as_ref(), index)
    }

    /// Reads every list item as a DSL value.
    pub fn values(&self) -> Result<Vec<Value>> {
        (0..self.len()).map(|index| self.value(index)).collect()
    }

    /// Reads `index` as a nested typed Arrow list view.
    pub fn list_items(&self, index: usize) -> Result<Option<ArrowList>> {
        self.check_index(index)?;
        read_list(self.array.as_ref(), index, "list item")
    }

    /// Reads `index` as a struct value, preserving Arrow field order.
    pub fn struct_fields(&self, index: usize) -> Result<Option<Vec<(String, Value)>>> {
        self.value(index)?.into_struct()
    }

    /// Reads `index` as a typed Arrow struct row view.
    pub fn struct_(&self, index: usize) -> Result<Option<ArrowStruct<'_>>> {
        self.check_index(index)?;
        read_struct(self.array.as_ref(), index, "list item")
    }

    /// Reads `index` as a custom struct decoded from [`ArrowStruct`].
    pub fn struct_as<T>(&self, index: usize) -> Result<Option<T>>
    where
        T: for<'row> TryFrom<ArrowStruct<'row>, Error = anyhow::Error>,
    {
        self.struct_(index)?.map(T::try_from).transpose()
    }

    fn check_index(&self, index: usize) -> Result<()> {
        if index >= self.len() {
            bail!(
                "list index {index} out of bounds for list of length {}",
                self.len()
            );
        }
        Ok(())
    }
}

fn read_u64(array: &dyn Array, row: usize, label: &str) -> Result<Option<u64>> {
    if array.is_null(row) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::UInt8 => array
            .as_any()
            .downcast_ref::<UInt8Array>()
            .context("UInt8 column downcast failed")?
            .value(row) as u64,
        DataType::UInt16 => array
            .as_any()
            .downcast_ref::<UInt16Array>()
            .context("UInt16 column downcast failed")?
            .value(row) as u64,
        DataType::UInt32 => array
            .as_any()
            .downcast_ref::<UInt32Array>()
            .context("UInt32 column downcast failed")?
            .value(row) as u64,
        DataType::UInt64 => array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .context("UInt64 column downcast failed")?
            .value(row),
        DataType::Int8 => non_negative_i64(
            array
                .as_any()
                .downcast_ref::<Int8Array>()
                .context("Int8 column downcast failed")?
                .value(row) as i64,
        )?,
        DataType::Int16 => non_negative_i64(
            array
                .as_any()
                .downcast_ref::<Int16Array>()
                .context("Int16 column downcast failed")?
                .value(row) as i64,
        )?,
        DataType::Int32 => non_negative_i64(
            array
                .as_any()
                .downcast_ref::<Int32Array>()
                .context("Int32 column downcast failed")?
                .value(row) as i64,
        )?,
        DataType::Int64 => non_negative_i64(
            array
                .as_any()
                .downcast_ref::<Int64Array>()
                .context("Int64 column downcast failed")?
                .value(row),
        )?,
        other => bail!("{label:?} must be an integer column, got {other:?}"),
    };
    Ok(Some(value))
}

fn non_negative_i64(value: i64) -> Result<u64> {
    if value < 0 {
        bail!("cannot read negative value {value} as u64");
    }
    Ok(value as u64)
}

fn read_i64(array: &dyn Array, row: usize, label: &str) -> Result<Option<i64>> {
    if array.is_null(row) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::Int8 => array
            .as_any()
            .downcast_ref::<Int8Array>()
            .context("Int8 column downcast failed")?
            .value(row) as i64,
        DataType::Int16 => array
            .as_any()
            .downcast_ref::<Int16Array>()
            .context("Int16 column downcast failed")?
            .value(row) as i64,
        DataType::Int32 => array
            .as_any()
            .downcast_ref::<Int32Array>()
            .context("Int32 column downcast failed")?
            .value(row) as i64,
        DataType::Int64 => array
            .as_any()
            .downcast_ref::<Int64Array>()
            .context("Int64 column downcast failed")?
            .value(row),
        DataType::UInt8 => array
            .as_any()
            .downcast_ref::<UInt8Array>()
            .context("UInt8 column downcast failed")?
            .value(row) as i64,
        DataType::UInt16 => array
            .as_any()
            .downcast_ref::<UInt16Array>()
            .context("UInt16 column downcast failed")?
            .value(row) as i64,
        DataType::UInt32 => array
            .as_any()
            .downcast_ref::<UInt32Array>()
            .context("UInt32 column downcast failed")?
            .value(row) as i64,
        DataType::UInt64 => {
            let value = array
                .as_any()
                .downcast_ref::<UInt64Array>()
                .context("UInt64 column downcast failed")?
                .value(row);
            if value > i64::MAX as u64 {
                bail!("cannot read u64 {value} as i64");
            }
            value as i64
        }
        other => bail!("{label:?} must be an integer column, got {other:?}"),
    };
    Ok(Some(value))
}

fn read_f64(array: &dyn Array, row: usize, label: &str) -> Result<Option<f64>> {
    if array.is_null(row) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::Float32 => array
            .as_any()
            .downcast_ref::<Float32Array>()
            .context("Float32 column downcast failed")?
            .value(row) as f64,
        DataType::Float64 => array
            .as_any()
            .downcast_ref::<Float64Array>()
            .context("Float64 column downcast failed")?
            .value(row),
        DataType::Int8 => array
            .as_any()
            .downcast_ref::<Int8Array>()
            .context("Int8 column downcast failed")?
            .value(row) as f64,
        DataType::Int16 => array
            .as_any()
            .downcast_ref::<Int16Array>()
            .context("Int16 column downcast failed")?
            .value(row) as f64,
        DataType::Int32 => array
            .as_any()
            .downcast_ref::<Int32Array>()
            .context("Int32 column downcast failed")?
            .value(row) as f64,
        DataType::Int64 => array
            .as_any()
            .downcast_ref::<Int64Array>()
            .context("Int64 column downcast failed")?
            .value(row) as f64,
        DataType::UInt8 => array
            .as_any()
            .downcast_ref::<UInt8Array>()
            .context("UInt8 column downcast failed")?
            .value(row) as f64,
        DataType::UInt16 => array
            .as_any()
            .downcast_ref::<UInt16Array>()
            .context("UInt16 column downcast failed")?
            .value(row) as f64,
        DataType::UInt32 => array
            .as_any()
            .downcast_ref::<UInt32Array>()
            .context("UInt32 column downcast failed")?
            .value(row) as f64,
        DataType::UInt64 => array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .context("UInt64 column downcast failed")?
            .value(row) as f64,
        other => bail!("{label:?} must be numeric, got {other:?}"),
    };
    Ok(Some(value))
}

fn read_bool(array: &dyn Array, row: usize, label: &str) -> Result<Option<bool>> {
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

fn read_string(array: &dyn Array, row: usize, label: &str) -> Result<Option<String>> {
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

fn read_list(array: &dyn Array, row: usize, label: &str) -> Result<Option<ArrowList>> {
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
) -> Result<Option<ArrowStruct<'a>>> {
    if array.is_null(row) {
        return Ok(None);
    }
    if let Some(array) = array.as_any().downcast_ref::<StructArray>() {
        return Ok(Some(ArrowStruct { array, row }));
    }
    bail!("{label:?} must be Struct, got {:?}", array.data_type())
}

impl TryFrom<ArrowRow<'_>> for () {
    type Error = anyhow::Error;

    fn try_from(_row: ArrowRow<'_>) -> Result<Self> {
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

/// Native Rust traversal kernel over typed node and edge payloads.
pub trait TypedKernel: Clone {
    type Node: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>;
    type Edge: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>;
    type State: Clone;

    fn node_fields(&self) -> Vec<PayloadField> {
        Vec::new()
    }

    fn edge_fields(&self) -> Vec<PayloadField> {
        Vec::new()
    }

    fn initial_state(
        &self,
        cx: &native::StartCtx<'_, Self::Node, Self::Edge>,
    ) -> Result<Self::State>;

    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, Self::Node, Self::Edge, Self::State>,
    ) -> Result<crate::Transition<Self::State>>;

    /// Return a conservative set of possible ending node IDs, or `None` if unknown.
    fn possible_targets<'a>(
        &'a self,
        _cx: &native::TargetCtx<'a, Self::Node, Self::Edge, Self::State>,
    ) -> Result<Option<std::borrow::Cow<'a, [NodeId]>>> {
        Ok(None)
    }

    /// Whether the target bound may change after the transition computes child state.
    fn targets_depend_on_child_state(&self) -> bool {
        true
    }
}

#[derive(Clone)]
pub(crate) struct TypedKernelAdapter<K> {
    kernel: K,
}

impl<K> TypedKernelAdapter<K> {
    pub(crate) fn new(kernel: K) -> Self {
        Self { kernel }
    }
}

impl<K> native::Kernel for TypedKernelAdapter<K>
where
    K: TypedKernel,
{
    type Node = K::Node;
    type Edge = K::Edge;
    type State = K::State;

    fn initial_state(
        &self,
        cx: &native::StartCtx<'_, Self::Node, Self::Edge>,
    ) -> Result<Self::State> {
        self.kernel.initial_state(cx)
    }

    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, Self::Node, Self::Edge, Self::State>,
    ) -> Result<crate::Transition<Self::State>> {
        self.kernel.transition(cx)
    }

    fn possible_targets<'a>(
        &'a self,
        cx: &native::TargetCtx<'a, Self::Node, Self::Edge, Self::State>,
    ) -> Result<Option<std::borrow::Cow<'a, [NodeId]>>> {
        self.kernel.possible_targets(cx)
    }

    fn targets_depend_on_child_state(&self) -> bool {
        self.kernel.targets_depend_on_child_state()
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
    pub nodes: Vec<OwnedGraphId>,
    pub edges: Vec<OwnedGraphId>,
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
    ) -> Result<Arc<InMemoryPayloads<K::Node, K::Edge>>>
    where
        K: TypedKernel + 'static,
        K::Node: Send + 'static,
        K::Edge: Send + 'static,
    {
        let slot = self.payload_slot(kernel)?;
        cached_payloads(&slot, graph, kernel, run.deadline, run.parallel)
    }

    fn payload_slot<K>(&self, kernel: &K) -> Result<PayloadSlot<K::Node, K::Edge>>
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
) -> Result<Arc<InMemoryPayloads<K::Node, K::Edge>>>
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
    });
    Ok(Arc::clone(slot.get_or_init(|| payloads)))
}

pub(crate) fn run_typed_eager<K>(
    graph: &Graph,
    kernel: K,
    run: SearchOptions,
) -> Result<OwnedSearchResult>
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
) -> Result<OwnedSearchResult>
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
) -> Result<OwnedSearchResult>
where
    K: TypedKernel + Sync,
    K::Node: Send + Sync,
    K::Edge: Send + Sync,
    K::State: serde::Serialize + Send + Sync,
{
    let store = graph.with_store((nodes, edges));
    let adapter = TypedKernelAdapter::new(kernel);
    search_owned(&store, &adapter, run, optimizations)
}

pub(crate) fn run_typed_parquet_lazy<K>(
    graph: &Graph,
    paths: ParquetPaths,
    kernel: K,
    run: SearchOptions,
) -> Result<OwnedSearchResult>
where
    K: TypedKernel + Sync,
    K::Node: Send + Sync,
    K::Edge: Send + Sync,
    K::State: serde::Serialize + Send + Sync,
{
    let (mut run, optimizations) = run.start();
    // Keep row-group prefetch and lazy I/O on the same traversal cursor.
    run.parallel = false;
    run.deadline.check()?;
    let payloads = ParquetPayloads::<K::Node, K::Edge>::open(
        graph,
        paths,
        kernel.node_fields(),
        kernel.edge_fields(),
    )?;
    let store = graph.with_store(payloads);
    let adapter = TypedKernelAdapter::new(kernel);
    search_owned(&store, &adapter, run, optimizations)
}

fn search_owned<K, G>(
    store: &G,
    kernel: &K,
    run: RunConfig,
    optimizations: Option<TargetOptions>,
) -> Result<OwnedSearchResult>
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
        materialize_lazy: materialize_owned_lazy::<G, K::State>,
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

impl<N, E> PluginPayloads for ParquetPayloads<N, E>
where
    N: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>,
    E: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>,
{
    const LOAD_PATH_PAYLOADS: bool = true;
}

impl<P: PluginPayloads> TypedStore for PayloadGraph<'_, P> {
    const LOAD_PATH_PAYLOADS: bool = P::LOAD_PATH_PAYLOADS;
}

/// Project directly from traversal state, avoiding intermediate typed path/state copies.
fn materialize_owned<G: TypedStore, S: serde::Serialize>(
    store: &G,
    arena: &[super::engine::PathEntry<S>],
    path: usize,
    intermediate_states: bool,
) -> Result<OwnedGraphPath> {
    materialize_owned_projected(store, arena, path, intermediate_states, |s| s)
}

fn materialize_owned_target<G: TypedStore, S: serde::Serialize>(
    store: &G,
    arena: &[super::engine::PathEntry<super::targets::TargetState<S>>],
    path: usize,
    intermediate_states: bool,
) -> Result<OwnedGraphPath> {
    materialize_owned_projected(store, arena, path, intermediate_states, |s| {
        s.state.as_ref().expect("requested state retained")
    })
}

fn materialize_owned_lazy<G: TypedStore, S: serde::Serialize>(
    store: &G,
    arena: &[super::engine::PathEntry<super::lazy::LazyState<S>>],
    path: usize,
    intermediate_states: bool,
) -> Result<OwnedGraphPath> {
    let completed = arena[path].state();
    let state = super::registry::encode_state(
        completed
            .final_state
            .as_ref()
            .expect("completed path has state"),
    )?;
    let intermediate_states = intermediate_states
        .then(|| {
            completed
                .history
                .as_ref()
                .expect("history retained")
                .iter()
                .map(super::registry::encode_state)
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let (nodes, edges) = owned_path_ids(store, arena, path, |_| Ok(()))?;
    Ok(OwnedGraphPath {
        nodes,
        edges,
        state,
        intermediate_states,
    })
}

fn materialize_owned_projected<G: TypedStore, S: serde::Serialize, T>(
    store: &G,
    arena: &[super::engine::PathEntry<T>],
    path: usize,
    intermediate_states: bool,
    project: impl Fn(&T) -> &S,
) -> Result<OwnedGraphPath> {
    let state = super::registry::encode_state(project(arena[path].state()))?;
    let mut history = intermediate_states.then(|| Vec::with_capacity(arena[path].depth + 1));
    let (nodes, edges) = owned_path_ids(store, arena, path, |entry| {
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
    arena: &[super::engine::PathEntry<T>],
    path: usize,
    mut capture: impl FnMut(&super::engine::PathEntry<T>) -> Result<()>,
) -> Result<(Vec<OwnedGraphId>, Vec<OwnedGraphId>)> {
    super::engine::collect_path(arena, path, |entry| {
        if G::LOAD_PATH_PAYLOADS {
            store.node(entry.node)?;
        }
        let node = store
            .external_node(entry.node)?
            .context("path references missing node")?
            .into_owned();
        let edge = entry
            .incoming_edge
            .map(|edge| -> Result<OwnedGraphId> {
                if G::LOAD_PATH_PAYLOADS {
                    store.edge(edge)?;
                }
                Ok(store
                    .external_edge(edge)?
                    .context("path references missing edge")?
                    .into_owned())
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

pub(crate) fn read_parquet_topology(paths: &ParquetPaths) -> Result<(RecordBatch, RecordBatch)> {
    let nodes = read_projected_parquet(&paths.nodes, &[PayloadField::new("id")])?;
    let fields = edge_topology_fields(parquet_schema(&paths.edges)?.as_ref())?;
    let edges = read_projected_parquet(&paths.edges, &fields)?;
    Ok((nodes, edges))
}

pub(crate) fn read_parquet_tables(paths: &ParquetPaths) -> Result<(RecordBatch, RecordBatch)> {
    let nodes = read_projected_parquet(&paths.nodes, &all_parquet_fields(&paths.nodes)?)?;
    let edges = read_projected_parquet(&paths.edges, &edge_table_fields(&paths.edges)?)?;
    Ok((nodes, edges))
}

fn all_parquet_fields(path: &Path) -> Result<Vec<PayloadField>> {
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

fn edge_table_fields(path: &Path) -> Result<Vec<PayloadField>> {
    let schema = parquet_schema(path)?;
    edge_fields(&schema)
}

fn edge_fields(schema: &Schema) -> Result<Vec<PayloadField>> {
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

fn edge_topology_fields(schema: &Schema) -> Result<[PayloadField; 3]> {
    Ok([
        PayloadField::new("id"),
        PayloadField::aliased(edge_src_col_from_schema(schema)?, "src"),
        PayloadField::aliased(edge_dest_col_from_schema(schema)?, "dest"),
    ])
}

fn edge_src_col_from_schema(schema: &Schema) -> Result<&'static str> {
    if schema.index_of("src_id").is_ok() {
        Ok("src_id")
    } else if schema.index_of("src").is_ok() {
        Ok("src")
    } else {
        bail!("edges parquet must contain 'src_id' or 'src'")
    }
}

fn edge_dest_col_from_schema(schema: &Schema) -> Result<&'static str> {
    if schema.index_of("dest_id").is_ok() {
        Ok("dest_id")
    } else if schema.index_of("dest").is_ok() {
        Ok("dest")
    } else {
        bail!("edges parquet must contain 'dest_id' or 'dest'")
    }
}

fn parquet_schema(path: &Path) -> Result<std::sync::Arc<Schema>> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("failed to read parquet metadata from {}", path.display()))?;
    Ok(builder.schema().clone())
}

fn decode_all<T>(batch: &RecordBatch, deadline: Deadline, parallel: bool) -> Result<Vec<T>>
where
    T: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error> + Send,
{
    const MIN_ROWS_PER_JOB: usize = 8_192;
    let rows = 0..batch.num_rows();
    let decode = |row| {
        deadline.check_every(row)?;
        T::try_from(ArrowRow::new(batch, row))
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

fn project_batch(batch: &RecordBatch, fields: &[PayloadField]) -> Result<RecordBatch> {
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

fn empty_batch(rows: usize) -> Result<RecordBatch> {
    RecordBatch::try_new_with_options(
        std::sync::Arc::new(Schema::empty()),
        Vec::new(),
        &arrow::record_batch::RecordBatchOptions::new().with_row_count(Some(rows)),
    )
    .context("failed to build empty payload batch")
}

fn read_projected_parquet(path: &Path, fields: &[PayloadField]) -> Result<RecordBatch> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("failed to read parquet metadata from {}", path.display()))?;
    read_projected_parquet_with_builder(path, builder, fields)
}

fn read_selected_parquet_with_builder(
    path: &Path,
    builder: ParquetRecordBatchReaderBuilder<File>,
    fields: &[PayloadField],
    rows: &[usize],
    total_rows: usize,
) -> Result<RecordBatch> {
    if rows.is_empty() {
        return empty_batch(0);
    }

    if let Some(&row) = rows.last()
        && row >= total_rows
    {
        bail!("row {row} is out of range for {}", path.display());
    }
    if fields.is_empty() {
        return empty_batch(rows.len());
    }

    let schema = builder.schema().clone();
    let indexes = fields
        .iter()
        .map(|field| {
            schema
                .index_of(&field.source)
                .with_context(|| format!("missing parquet column {:?}", field.source))
        })
        .collect::<Result<Vec<_>>>()?;
    let projection = parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), indexes);
    let ranges = rows.iter().copied().map(|row| row..row + 1);
    let reader = builder
        .with_projection(projection)
        .with_row_selection(RowSelection::from_consecutive_ranges(ranges, total_rows))
        .build()
        .with_context(|| format!("failed to build parquet reader for {}", path.display()))?;

    let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
    let batch = concat_batches(&batches)?;
    if batch.num_rows() != rows.len() {
        bail!(
            "selected {} rows from {} but parquet reader returned {}",
            rows.len(),
            path.display(),
            batch.num_rows()
        );
    }
    alias_batch(batch, fields)
}

fn read_projected_parquet_with_builder(
    path: &Path,
    builder: ParquetRecordBatchReaderBuilder<File>,
    fields: &[PayloadField],
) -> Result<RecordBatch> {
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
        .collect::<Result<Vec<_>>>()?;
    let projection = parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), indexes);
    let reader = builder
        .with_projection(projection)
        .build()
        .with_context(|| format!("failed to build parquet reader for {}", path.display()))?;

    let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
    let batch = concat_batches(&batches)?;
    alias_batch(batch, fields)
}

fn concat_batches(batches: &[RecordBatch]) -> Result<RecordBatch> {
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
                .collect::<Result<Vec<_>>>()?;
            RecordBatch::try_new(schema.clone(), columns).context("failed to concatenate batches")
        }
    }
}

fn alias_batch(batch: RecordBatch, fields: &[PayloadField]) -> Result<RecordBatch> {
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

fn decode_selected<T>(
    batch: RecordBatch,
    rows: impl IntoIterator<Item = usize>,
) -> Result<Vec<(usize, T)>>
where
    T: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>,
{
    rows.into_iter()
        .enumerate()
        .map(|(offset, row)| {
            T::try_from(ArrowRow::new(&batch, offset)).map(|payload| (row, payload))
        })
        .collect()
}

fn read_many<T>(
    source: &ParquetPayloadFile,
    fields: &[PayloadField],
    rows: Vec<usize>,
) -> Result<Vec<(usize, T)>>
where
    T: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>,
{
    // missing_rows already sorted and deduplicated the demand set.
    if rows.is_empty() {
        return Ok(Vec::new());
    }

    let batch = source.read_selected(fields, &rows)?;
    decode_selected(batch, rows)
}

struct ParquetPayloadFile {
    path: PathBuf,
    file: File,
    metadata: ArrowReaderMetadata,
    row_group_offsets: Vec<usize>,
    stats: LazyPayloadIoStats,
}

#[derive(Default)]
struct LazyPayloadIoStats {
    read_calls: AtomicUsize,
    requested_rows: AtomicUsize,
    selected_rows: AtomicUsize,
    row_groups: AtomicUsize,
}

#[derive(Default, Clone, Copy)]
struct LazyPayloadIoSnapshot {
    read_calls: usize,
    requested_rows: usize,
    selected_rows: usize,
    row_groups: usize,
}

impl LazyPayloadIoStats {
    fn record_read(&self, requested_rows: usize, selected_rows: usize, row_groups: usize) {
        self.read_calls.fetch_add(1, Ordering::Relaxed);
        self.requested_rows
            .fetch_add(requested_rows, Ordering::Relaxed);
        self.selected_rows
            .fetch_add(selected_rows, Ordering::Relaxed);
        self.row_groups.fetch_add(row_groups, Ordering::Relaxed);
    }

    fn snapshot(&self) -> LazyPayloadIoSnapshot {
        LazyPayloadIoSnapshot {
            read_calls: self.read_calls.load(Ordering::Relaxed),
            requested_rows: self.requested_rows.load(Ordering::Relaxed),
            selected_rows: self.selected_rows.load(Ordering::Relaxed),
            row_groups: self.row_groups.load(Ordering::Relaxed),
        }
    }
}

impl ParquetPayloadFile {
    fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        let file =
            File::open(&path).with_context(|| format!("failed to open {}", path.display()))?;
        let metadata = ArrowReaderMetadata::load(&file, Default::default())
            .with_context(|| format!("failed to read parquet metadata from {}", path.display()))?;
        let row_group_offsets = row_group_offsets(metadata.metadata());
        Ok(Self {
            path,
            file,
            metadata,
            row_group_offsets,
            stats: LazyPayloadIoStats::default(),
        })
    }

    fn payload_fields(&self, topology_columns: &[&str]) -> Vec<PayloadField> {
        self.metadata
            .schema()
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .filter(|name| !topology_columns.contains(name))
            .map(PayloadField::new)
            .collect()
    }

    fn row_count(&self) -> usize {
        self.row_group_offsets.last().copied().unwrap_or(0)
    }

    fn builder(&self) -> Result<ParquetRecordBatchReaderBuilder<File>> {
        let file = self
            .file
            .try_clone()
            .with_context(|| format!("failed to clone file handle for {}", self.path.display()))?;
        Ok(ParquetRecordBatchReaderBuilder::new_with_metadata(
            file,
            self.metadata.clone(),
        ))
    }

    fn read_projected(&self, fields: &[PayloadField]) -> Result<RecordBatch> {
        read_projected_parquet_with_builder(&self.path, self.builder()?, fields)
    }

    fn read_selected(&self, fields: &[PayloadField], rows: &[usize]) -> Result<RecordBatch> {
        let selection = self.selection(rows)?;
        if fields.is_empty() {
            return empty_batch(rows.len());
        }
        self.stats.record_read(
            rows.len(),
            selection.selected_rows,
            selection.row_groups.len(),
        );

        let builder = self.builder()?.with_row_groups(selection.row_groups);
        read_selected_parquet_with_builder(
            &self.path,
            builder,
            fields,
            &selection.relative_rows,
            selection.selected_rows,
        )
    }

    fn selection(&self, rows: &[usize]) -> Result<RowGroupSelection> {
        if rows.is_empty() {
            return Ok(RowGroupSelection {
                row_groups: Vec::new(),
                relative_rows: Vec::new(),
                selected_rows: 0,
            });
        }

        let total_rows = self.row_count();
        if let Some(&row) = rows.last()
            && row >= total_rows
        {
            bail!("row {row} is out of range for {}", self.path.display());
        }

        let mut row_groups = Vec::new();
        for &row in rows {
            let group = self.row_group(row);
            if row_groups.last().copied() != Some(group) {
                row_groups.push(group);
            }
        }

        let mut selected_offsets = HashMap::with_capacity(row_groups.len());
        let mut selected_rows = 0usize;
        for &group in &row_groups {
            selected_offsets.insert(group, selected_rows);
            selected_rows += self.row_group_offsets[group + 1] - self.row_group_offsets[group];
        }

        let relative_rows = rows
            .iter()
            .map(|&row| {
                let group = self.row_group(row);
                selected_offsets[&group] + row - self.row_group_offsets[group]
            })
            .collect();

        Ok(RowGroupSelection {
            row_groups,
            relative_rows,
            selected_rows,
        })
    }

    fn row_group(&self, row: usize) -> usize {
        self.row_group_offsets
            .partition_point(|&offset| offset <= row)
            - 1
    }

    fn stats(&self) -> LazyPayloadIoSnapshot {
        self.stats.snapshot()
    }
}

struct RowGroupSelection {
    row_groups: Vec<usize>,
    relative_rows: Vec<usize>,
    selected_rows: usize,
}

fn row_group_offsets(metadata: &parquet::file::metadata::ParquetMetaData) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(metadata.num_row_groups() + 1);
    offsets.push(0);
    for group in 0..metadata.num_row_groups() {
        let next = offsets[group] + metadata.row_group(group).num_rows() as usize;
        offsets.push(next);
    }
    offsets
}

impl Graph {
    /// Loads Parquet topology and decodes native payloads as the search reaches them.
    ///
    /// The topology and payloads use the same open files. Each payload type decodes
    /// an [`ArrowRow`] containing payload columns. The provider caches decoded
    /// rows for the graph's lifetime and batches reads from a serial frontier.
    /// Keep the backing files stable while the graph is in use.
    pub fn from_parquet_lazy<N, E>(
        nodes: impl Into<PathBuf>,
        edges: impl Into<PathBuf>,
    ) -> Result<PayloadGraph<'static, ParquetPayloads<N, E>>>
    where
        N: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>,
        E: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>,
    {
        let nodes = ParquetPayloadFile::open(nodes)?;
        let edges = ParquetPayloadFile::open(edges)?;
        let graph = Graph::from_arrow(
            nodes.read_projected(&[PayloadField::new("id")])?,
            edges.read_projected(&edge_topology_fields(edges.metadata.schema())?)?,
        )?;
        let node_fields = nodes.payload_fields(&["id"]);
        let edge_fields = edges.payload_fields(&["id", "src", "src_id", "dest", "dest_id"]);
        let payloads = ParquetPayloads::new(nodes, edges, node_fields, edge_fields);
        Ok(PayloadGraph::new(Owner::Shared(Arc::new(graph)), payloads).serial())
    }
}

/// Row-group-backed payload storage built by [`Graph::from_parquet_lazy`].
pub struct ParquetPayloads<N, E> {
    nodes: ParquetRows<N>,
    edges: ParquetRows<E>,
}

impl<N, E> ParquetPayloads<N, E> {
    fn new(
        nodes: ParquetPayloadFile,
        edges: ParquetPayloadFile,
        node_fields: Vec<PayloadField>,
        edge_fields: Vec<PayloadField>,
    ) -> Self {
        Self {
            nodes: ParquetRows::new(nodes, node_fields),
            edges: ParquetRows::new(edges, edge_fields),
        }
    }

    fn open(
        graph: &Graph,
        paths: ParquetPaths,
        node_fields: Vec<PayloadField>,
        edge_fields: Vec<PayloadField>,
    ) -> Result<Self> {
        let nodes = ParquetPayloadFile::open(paths.nodes)?;
        let edges = ParquetPayloadFile::open(paths.edges)?;
        anyhow::ensure!(
            nodes.row_count() == graph.node_count() && edges.row_count() == graph.edge_count(),
            "Parquet payload row counts do not match the graph topology"
        );
        Ok(Self::new(nodes, edges, node_fields, edge_fields))
    }
}

impl<N, E> GraphStore for ParquetPayloads<N, E>
where
    N: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>,
    E: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>,
{
    type Node = N;
    type Edge = E;

    fn node(&self, id: NodeId) -> Result<&N> {
        self.nodes.get(id as usize)
    }

    fn edge(&self, id: EdgeId) -> Result<&E> {
        self.edges.get(id as usize)
    }

    fn prefetches_outgoing(&self) -> bool {
        !self.nodes.fields.is_empty() || !self.edges.fields.is_empty()
    }

    fn prefetch_payloads(&self, graph: &Graph, sources: &[NodeId]) -> Result<()> {
        if !self.nodes.fields.is_empty() {
            self.nodes.fill(
                sources
                    .iter()
                    .copied()
                    .flat_map(|src| {
                        let (_, destinations) = graph.repo.outgoing_slice(src);
                        std::iter::once(src).chain(destinations.iter().copied())
                    })
                    .map(|id| id as usize),
            )?;
        }
        if !self.edges.fields.is_empty() {
            self.edges.fill(
                sources
                    .iter()
                    .flat_map(|&src| graph.repo.outgoing_slice(src).0.iter().copied())
                    .map(|id| id as usize),
            )?;
        }
        Ok(())
    }

    fn update_stats(&self, stats: &mut SearchStats) {
        let nodes = self.nodes.file.stats();
        let edges = self.edges.file.stats();
        stats.materialized_node_payloads = self.nodes.loaded.load(Ordering::Relaxed);
        stats.materialized_edge_payloads = self.edges.loaded.load(Ordering::Relaxed);
        stats.lazy_payload_read_calls = nodes.read_calls + edges.read_calls;
        stats.lazy_payload_requested_rows = nodes.requested_rows + edges.requested_rows;
        stats.lazy_payload_selected_rows = nodes.selected_rows + edges.selected_rows;
        stats.lazy_payload_row_groups = nodes.row_groups + edges.row_groups;
    }
}

const PAYLOAD_PAGE_ROWS: usize = 256;

struct ParquetRows<T> {
    file: ParquetPayloadFile,
    fields: Vec<PayloadField>,
    // Consecutive rows share an allocation. Untouched pages have one empty
    // slot regardless of the size of a decoded row.
    pages: Vec<OnceLock<Box<[OnceLock<T>]>>>,
    loading: Mutex<()>,
    loaded: AtomicUsize,
}

impl<T> ParquetRows<T> {
    fn new(file: ParquetPayloadFile, fields: Vec<PayloadField>) -> Self {
        let pages = (0..file.row_count().div_ceil(PAYLOAD_PAGE_ROWS))
            .map(|_| OnceLock::new())
            .collect();
        Self {
            file,
            fields,
            pages,
            loading: Mutex::new(()),
            loaded: AtomicUsize::new(0),
        }
    }

    fn cached(&self, row: usize) -> Option<&T> {
        self.pages[row / PAYLOAD_PAGE_ROWS].get()?[row % PAYLOAD_PAGE_ROWS].get()
    }

    fn validate_row(&self, row: usize) -> Result<()> {
        anyhow::ensure!(
            row < self.file.row_count(),
            "payload row {row} is out of range in {}",
            self.file.path.display()
        );
        Ok(())
    }
}

impl<T> ParquetRows<T>
where
    T: for<'row> TryFrom<ArrowRow<'row>, Error = anyhow::Error>,
{
    fn fill(&self, rows: impl IntoIterator<Item = usize>) -> Result<()> {
        let mut missing = Vec::new();
        for row in rows {
            self.validate_row(row)?;
            if self.cached(row).is_none() {
                missing.push(row);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        // Parquet readers clone the file descriptor and share its seek position.
        // Serialize misses and recheck the cache after another caller completes.
        let _loading = self.loading.lock().unwrap_or_else(PoisonError::into_inner);
        missing.retain(|&row| self.cached(row).is_none());
        missing.sort_unstable();
        missing.dedup();

        for (row, payload) in read_many::<T>(&self.file, &self.fields, missing)? {
            let page_index = row / PAYLOAD_PAGE_ROWS;
            let page = self.pages[page_index].get_or_init(|| {
                let rows =
                    (self.file.row_count() - page_index * PAYLOAD_PAGE_ROWS).min(PAYLOAD_PAGE_ROWS);
                (0..rows).map(|_| OnceLock::new()).collect()
            });
            if page[row % PAYLOAD_PAGE_ROWS].set(payload).is_ok() {
                self.loaded.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    fn get(&self, row: usize) -> Result<&T> {
        self.validate_row(row)?;
        if let Some(payload) = self.cached(row) {
            return Ok(payload);
        }
        self.fill([row])?;
        Ok(self
            .cached(row)
            .expect("successfully loaded row must be cached"))
    }
}

struct TypedStream<K: TypedKernel, G> {
    store: G,
    kernel: TypedKernelAdapter<K>,
    cursor: SearchCursor<K::State, ()>,
}

impl<K, G> super::NativeBatchStream for TypedStream<K, G>
where
    K: TypedKernel + Send + Sync + 'static,
    K::State: serde::Serialize + Send + Sync,
    G: TypedStore<Node = K::Node, Edge = K::Edge> + Send + Sync,
{
    fn next_batch(&mut self, size: usize) -> Result<Option<OwnedSearchResult>> {
        let paths = self.cursor.next_batch(
            native::NativeSearchAdapter {
                store: &self.store,
                kernel: &self.kernel,
                materialize: materialize_owned::<G, K::State>,
                materialize_target: materialize_owned_target::<G, K::State>,
                materialize_lazy: materialize_owned_lazy::<G, K::State>,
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
) -> Result<Box<dyn super::NativeBatchStream>>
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
        let store = PayloadGraph::new(Owner::Shared(graph), payloads);
        Ok(super::stream::managed(TypedStream {
            store,
            kernel: TypedKernelAdapter::new(kernel),
            cursor,
        }))
    }))
}

pub(crate) fn stream_typed_parquet_lazy<K>(
    graph: Arc<Graph>,
    paths: ParquetPaths,
    kernel: K,
    run: SearchOptions,
) -> Result<Box<dyn super::NativeBatchStream>>
where
    K: TypedKernel + Send + Sync + 'static,
    K::Node: Send + Sync + 'static,
    K::Edge: Send + Sync + 'static,
    K::State: serde::Serialize + Send + Sync,
{
    let (mut run, optimizations) = run.start();
    run.parallel = false;
    let deadline = run.deadline;
    let cursor = SearchCursor::new(run, optimizations)?;
    Ok(super::stream::deferred(move || {
        deadline.check()?;
        let payloads = ParquetPayloads::<K::Node, K::Edge>::open(
            &graph,
            paths,
            kernel.node_fields(),
            kernel.edge_fields(),
        )?;
        Ok(super::stream::managed(TypedStream {
            store: PayloadGraph::new(Owner::Shared(graph), payloads),
            kernel: TypedKernelAdapter::new(kernel),
            cursor,
        }))
    }))
}
