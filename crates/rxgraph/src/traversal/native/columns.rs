//! Eager, statically bound payload columns for native traversal.
//!
//! Bind typed fields once with [`ColumnStore::column`], retain the handles in
//! a kernel, and read them using the field accessors on [`super::EdgeCtx`] or
//! [`super::StartCtx`]. This avoids a name lookup and type downcast on each
//! transition. Column-backed graph contexts and paths still
//! have unit payloads; use graph row views or field handles with their IDs.
//! See `examples/eager_columns.rs` for a complete kernel.
use super::GraphStore;
use crate::{EdgeId, GraphError, GraphStorage as Graph, NodeId};
use arrow::{
    array::{
        Array, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
        Int64Array, LargeStringArray, StringArray, StringViewArray, UInt8Array, UInt16Array,
        UInt32Array, UInt64Array,
    },
    record_batch::RecordBatch,
};
use std::{any::Any, collections::HashMap};

/// A bound typed column. Missing and wrong-typed columns fail at binding;
/// nulls and invalid row IDs remain distinct at read time.
pub trait Column<T> {
    fn get(&self, row: usize) -> Result<Option<T>, GraphError>;
}

/// A borrowed value from a bound column; supports unsized values such as `str`.
pub trait ColumnRef<T: ?Sized> {
    fn get_ref(&self, row: usize) -> Result<Option<&T>, GraphError>;
}

/// Number of rows in a column store.
pub trait ColumnRows {
    fn row_count(&self) -> usize;
}

/// Binds a typed column once. The associated handle enables static dispatch.
pub trait ColumnStore<T>: ColumnRows {
    type Bound<'a>
    where
        Self: 'a;
    fn column(&self, name: &str) -> Result<Self::Bound<'_>, GraphError>;
}

struct NativeData<T> {
    values: Vec<T>,
    valid: Option<Vec<bool>>,
}
/// A collection of eager independent native field arrays.
#[derive(Default)]
pub struct NativeColumns {
    rows: usize,
    columns: HashMap<String, Box<dyn Any + Send + Sync>>,
}
impl NativeColumns {
    pub fn new(rows: usize) -> Self {
        Self {
            rows,
            columns: HashMap::new(),
        }
    }
    pub fn insert<T: Send + Sync + 'static>(
        &mut self,
        name: impl Into<String>,
        values: Vec<T>,
        valid: Option<Vec<bool>>,
    ) -> Result<(), GraphError> {
        if values.len() != self.rows || valid.as_ref().is_some_and(|v| v.len() != self.rows) {
            return Err(GraphError::message(
                "column length does not match row count",
            ));
        }
        let name = name.into();
        if self.columns.contains_key(&name) {
            return Err(GraphError::message(format!("duplicate column {name:?}")));
        }
        self.columns
            .insert(name, Box::new(NativeData { values, valid }));
        Ok(())
    }
}
pub struct NativeColumn<'a, T>(&'a NativeData<T>);
impl<T: Clone> Column<T> for NativeColumn<'_, T> {
    #[inline]
    fn get(&self, row: usize) -> Result<Option<T>, GraphError> {
        let value = self
            .0
            .values
            .get(row)
            .ok_or_else(|| GraphError::message("column row out of range"))?;
        if self.0.valid.as_ref().is_some_and(|v| !v[row]) {
            Ok(None)
        } else {
            Ok(Some(value.clone()))
        }
    }
}
impl<T> ColumnRef<T> for NativeColumn<'_, T> {
    fn get_ref(&self, row: usize) -> Result<Option<&T>, GraphError> {
        let value = self
            .0
            .values
            .get(row)
            .ok_or_else(|| GraphError::message("column row out of range"))?;
        if self.0.valid.as_ref().is_some_and(|v| !v[row]) {
            Ok(None)
        } else {
            Ok(Some(value))
        }
    }
}
impl ColumnRef<str> for NativeColumn<'_, String> {
    fn get_ref(&self, row: usize) -> Result<Option<&str>, GraphError> {
        Ok(<Self as ColumnRef<String>>::get_ref(self, row)?.map(String::as_str))
    }
}
impl<T: Send + Sync + 'static> ColumnStore<T> for NativeColumns {
    type Bound<'a> = NativeColumn<'a, T>;
    fn column(&self, name: &str) -> Result<Self::Bound<'_>, GraphError> {
        let col = self
            .columns
            .get(name)
            .ok_or_else(|| GraphError::message(format!("missing column {name:?}")))?;
        let col = col
            .downcast_ref::<NativeData<T>>()
            .ok_or_else(|| GraphError::message(format!("wrong type for column {name:?}")))?;
        Ok(NativeColumn(col))
    }
}
impl ColumnRows for NativeColumns {
    fn row_count(&self) -> usize {
        self.rows
    }
}

/// Mapping between a logical field type and its bound Arrow array.
/// Implement this trait to bind additional Arrow logical types. Nested arrays are
/// not decoded by the built-in implementations and fail binding by type.
pub trait ArrowValue: 'static {
    type Bound<'a>;
    fn bind(array: &dyn Array) -> Option<Self::Bound<'_>>;
    fn len(bound: &Self::Bound<'_>) -> usize;
    fn is_null(bound: &Self::Bound<'_>, row: usize) -> bool;
    fn value(bound: &Self::Bound<'_>, row: usize) -> Self;
}
macro_rules! arrow_value {
    ($t:ty, $array:ty) => {
        impl ArrowValue for $t {
            type Bound<'a> = &'a $array;
            fn bind(array: &dyn Array) -> Option<Self::Bound<'_>> {
                array.as_any().downcast_ref::<$array>()
            }
            #[inline]
            fn len(array: &Self::Bound<'_>) -> usize {
                array.len()
            }
            #[inline]
            fn is_null(array: &Self::Bound<'_>, row: usize) -> bool {
                array.is_null(row)
            }
            #[inline]
            fn value(array: &Self::Bound<'_>, row: usize) -> Self {
                array.value(row)
            }
        }
    };
}
arrow_value!(u8, UInt8Array);
arrow_value!(u16, UInt16Array);
arrow_value!(u32, UInt32Array);
arrow_value!(u64, UInt64Array);
arrow_value!(i8, Int8Array);
arrow_value!(i16, Int16Array);
arrow_value!(i32, Int32Array);
arrow_value!(i64, Int64Array);
arrow_value!(f32, Float32Array);
arrow_value!(f64, Float64Array);
arrow_value!(bool, BooleanArray);
/// Bound representation for any supported Arrow string array.
pub enum ArrowString<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
}
impl ArrowString<'_> {
    fn array(&self) -> &dyn Array {
        match self {
            Self::Utf8(a) => *a,
            Self::LargeUtf8(a) => *a,
            Self::Utf8View(a) => *a,
        }
    }
    fn value(&self, row: usize) -> &str {
        match self {
            Self::Utf8(a) => a.value(row),
            Self::LargeUtf8(a) => a.value(row),
            Self::Utf8View(a) => a.value(row),
        }
    }
}
impl ArrowValue for String {
    type Bound<'a> = ArrowString<'a>;
    fn bind(array: &dyn Array) -> Option<Self::Bound<'_>> {
        array
            .as_any()
            .downcast_ref::<StringArray>()
            .map(ArrowString::Utf8)
            .or_else(|| {
                array
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .map(ArrowString::LargeUtf8)
            })
            .or_else(|| {
                array
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .map(ArrowString::Utf8View)
            })
    }
    fn len(array: &Self::Bound<'_>) -> usize {
        array.array().len()
    }
    fn is_null(array: &Self::Bound<'_>, row: usize) -> bool {
        array.array().is_null(row)
    }
    fn value(array: &Self::Bound<'_>, row: usize) -> Self {
        array.value(row).to_owned()
    }
}
/// An eagerly loaded Arrow batch, also used for eager Parquet payloads.
#[derive(Clone)]
pub struct ArrowColumns(RecordBatch);
impl ArrowColumns {
    pub fn new(batch: RecordBatch) -> Self {
        Self(batch)
    }
    /// Bind an arbitrary Arrow array for types without an ArrowValue mapping.
    pub fn array(&self, name: &str) -> Result<&dyn Array, GraphError> {
        self.0
            .column_by_name(name)
            .map(|array| array.as_ref())
            .ok_or_else(|| GraphError::message(format!("missing column {name:?}")))
    }
}
pub struct ArrowColumn<'a, T: ArrowValue>(T::Bound<'a>);
impl<T: ArrowValue> Column<T> for ArrowColumn<'_, T> {
    #[inline]
    fn get(&self, row: usize) -> Result<Option<T>, GraphError> {
        if row >= T::len(&self.0) {
            return Err(GraphError::message("column row out of range"));
        }
        Ok((!T::is_null(&self.0, row)).then(|| T::value(&self.0, row)))
    }
}
impl ColumnRef<str> for ArrowColumn<'_, String> {
    fn get_ref(&self, row: usize) -> Result<Option<&str>, GraphError> {
        if row >= self.0.array().len() {
            return Err(GraphError::message("column row out of range"));
        }
        Ok((!self.0.array().is_null(row)).then(|| self.0.value(row)))
    }
}
impl<T: ArrowValue> ColumnStore<T> for ArrowColumns {
    type Bound<'a> = ArrowColumn<'a, T>;
    fn column(&self, name: &str) -> Result<Self::Bound<'_>, GraphError> {
        let col = self.array(name)?;
        Ok(ArrowColumn(T::bind(col).ok_or_else(|| {
            GraphError::message(format!("wrong type for column {name:?}"))
        })?))
    }
}
impl ColumnRows for ArrowColumns {
    fn row_count(&self) -> usize {
        self.0.num_rows()
    }
}

/// Node and edge columns attached to an existing graph.
pub struct ColumnPayloads<N, E> {
    nodes: N,
    edges: E,
}
impl<N: ColumnRows, E: ColumnRows> GraphStore for ColumnPayloads<N, E> {
    type Node = ();
    type Edge = ();
    fn validate(&self, graph: &Graph) -> Result<(), GraphError> {
        if graph.node_count() != self.nodes.row_count()
            || graph.edge_count() != self.edges.row_count()
        {
            return Err(GraphError::message(
                "column row count does not match topology",
            ));
        }
        Ok(())
    }
    fn node(&self, id: NodeId) -> Result<&(), GraphError> {
        if id.0 >= self.nodes.row_count() {
            Err(GraphError::message("node row out of range"))
        } else {
            Ok(&())
        }
    }
    fn edge(&self, id: EdgeId) -> Result<&(), GraphError> {
        if id.0 >= self.edges.row_count() {
            Err(GraphError::message("edge row out of range"))
        } else {
            Ok(&())
        }
    }
}
impl Graph {
    /// Attach eager node and edge columns to this graph's existing CSR.
    pub fn with_columns<N: ColumnRows, E: ColumnRows>(
        &self,
        nodes: N,
        edges: E,
    ) -> Result<Graph<super::Native<'_, ColumnPayloads<N, E>>>, GraphError> {
        self.with_store(ColumnPayloads { nodes, edges })
    }
    /// Bind the Arrow batches of an eager Arrow or Parquet graph as columns.
    pub fn with_arrow_columns(
        &self,
    ) -> Result<Graph<super::Native<'_, ColumnPayloads<ArrowColumns, ArrowColumns>>>, GraphError>
    {
        self.with_columns(
            ArrowColumns::new(self.node_payloads().clone()),
            ArrowColumns::new(self.edge_payloads().clone()),
        )
    }
}
/// Borrowed view of a single row in an eager column store.
pub struct ColumnRow<'a, S> {
    id: usize,
    columns: &'a S,
}
impl<S> ColumnRow<'_, S> {
    /// Read a field bound from this row's column store.
    /// Bind outside a hot traversal loop.
    pub fn get<T>(&self, column: &impl Column<T>) -> Result<Option<T>, GraphError> {
        column.get(self.id)
    }
    /// Borrow a field bound from this row's column store, such as a string.
    pub fn get_ref<'a, T: ?Sized>(
        &self,
        column: &'a impl ColumnRef<T>,
    ) -> Result<Option<&'a T>, GraphError> {
        column.get_ref(self.id)
    }
    /// Bind and read a field by name.
    pub fn field<'a, T>(&'a self, name: &str) -> Result<Option<T>, GraphError>
    where
        S: ColumnStore<T>,
        S::Bound<'a>: Column<T>,
    {
        self.columns.column(name)?.get(self.id)
    }
}
impl<N, E> Graph<super::Native<'_, ColumnPayloads<N, E>>> {
    pub fn node_columns(&self) -> &N {
        &self.payloads().nodes
    }
    pub fn edge_columns(&self) -> &E {
        &self.payloads().edges
    }
}
impl<N: ColumnRows, E: ColumnRows> Graph<super::Native<'_, ColumnPayloads<N, E>>> {
    pub fn node_row(&self, id: NodeId) -> Result<ColumnRow<'_, N>, GraphError> {
        if id.0 >= self.node_columns().row_count() {
            return Err(GraphError::message("node row out of range"));
        }
        Ok(ColumnRow {
            id: id.0,
            columns: self.node_columns(),
        })
    }
    pub fn edge_row(&self, id: EdgeId) -> Result<ColumnRow<'_, E>, GraphError> {
        if id.0 >= self.edge_columns().row_count() {
            return Err(GraphError::message("edge row out of range"));
        }
        Ok(ColumnRow {
            id: id.0,
            columns: self.edge_columns(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        SearchOptions, Transition,
        traversal::native::{EdgeCtx, Kernel, StartCtx},
    };
    use arrow::{
        array::{ArrayRef, Int64Array, StringArray},
        datatypes::{DataType, Field, Schema},
    };
    use std::sync::Arc;
    struct FareKernel<C>(C);
    impl<C: Column<u64>> Kernel for FareKernel<C> {
        type Node = ();
        type Edge = ();
        type State = u64;
        type Error = GraphError;
        fn initial_state(&self, _: &StartCtx<'_, (), ()>) -> Result<u64, GraphError> {
            Ok(0)
        }
        fn transition(
            &self,
            cx: &EdgeCtx<'_, '_, (), (), u64>,
        ) -> Result<Transition<u64>, GraphError> {
            Ok(match cx.edge_field(&self.0)? {
                Some(fare) => Transition::Complete(*cx.state() + fare),
                None => Transition::Reject,
            })
        }
    }
    type TestPath = (Vec<usize>, Vec<usize>, u64);

    fn run<'a, N: ColumnRows + Sync, E: ColumnRows + ColumnStore<u64> + Sync>(
        graph: &'a Graph<super::super::Native<'_, ColumnPayloads<N, E>>>,
    ) -> Result<Vec<TestPath>, GraphError>
    where
        E::Bound<'a>: Column<u64> + Sync,
    {
        let fare = graph.edge_columns().column("fare")?;
        let result = graph
            .search(
                FareKernel(fare),
                SearchOptions {
                    start_nodes: vec![NodeId(0)],
                    max_depth: Some(1),
                    parallel: false,
                    ..SearchOptions::default()
                },
            )
            .map_err(GraphError::message)?;
        Ok(result
            .paths
            .iter()
            .map(|p| {
                (
                    p.nodes.iter().map(|n| n.id.0).collect(),
                    p.edges.iter().map(|e| e.id.0).collect(),
                    p.state,
                )
            })
            .collect())
    }
    struct DetailKernel<R, N, F, E> {
        risk: R,
        node_name: N,
        fare: F,
        edge_name: E,
    }
    impl<R: Column<i64>, N: ColumnRef<str>, F: Column<u64>, E: ColumnRef<str>> Kernel
        for DetailKernel<R, N, F, E>
    {
        type Node = ();
        type Edge = ();
        type State = i64;
        type Error = GraphError;
        fn initial_state(&self, cx: &StartCtx<'_, (), ()>) -> Result<i64, GraphError> {
            assert_eq!(cx.node_field_ref(&self.node_name)?, Some("zero"));
            Ok(cx.node_field(&self.risk)?.unwrap())
        }
        fn transition(
            &self,
            cx: &EdgeCtx<'_, '_, (), (), i64>,
        ) -> Result<Transition<i64>, GraphError> {
            assert_eq!(cx.src_field(&self.risk)?, Some(-1));
            assert_eq!(cx.src_field_ref(&self.node_name)?, Some("zero"));
            let (expected_dest, expected_name) = if cx.dest_id() == NodeId(1) {
                ("one", "a")
            } else {
                ("two", "b")
            };
            assert_eq!(cx.dest_field_ref(&self.node_name)?, Some(expected_dest));
            assert_eq!(cx.edge_field_ref(&self.edge_name)?, Some(expected_name));
            Ok(match cx.edge_field(&self.fare)? {
                Some(fare) => Transition::Complete(
                    *cx.state() + cx.dest_field(&self.risk)?.unwrap() + fare as i64,
                ),
                None => Transition::Reject,
            })
        }
    }
    fn check_details<'a, N, E>(
        graph: &'a Graph<super::super::Native<'_, ColumnPayloads<N, E>>>,
    ) -> Result<(), Box<dyn std::error::Error>>
    where
        N: ColumnRows + ColumnStore<i64> + ColumnStore<String> + Sync,
        E: ColumnRows + ColumnStore<u64> + ColumnStore<String> + Sync,
        <N as ColumnStore<i64>>::Bound<'a>: Column<i64> + Sync,
        <N as ColumnStore<String>>::Bound<'a>: ColumnRef<str> + Sync,
        <E as ColumnStore<u64>>::Bound<'a>: Column<u64> + Sync,
        <E as ColumnStore<String>>::Bound<'a>: ColumnRef<str> + Sync,
    {
        let risk = <N as ColumnStore<i64>>::column(graph.node_columns(), "risk")?;
        let node_name = <N as ColumnStore<String>>::column(graph.node_columns(), "name")?;
        let fare = <E as ColumnStore<u64>>::column(graph.edge_columns(), "fare")?;
        let edge_name = <E as ColumnStore<String>>::column(graph.edge_columns(), "name")?;
        let opts = SearchOptions {
            start_nodes: vec![NodeId(0)],
            max_depth: Some(1),
            strategy: crate::TraversalStrategy::DepthFirst,
            parallel: false,
            ..Default::default()
        };
        let result = graph.search(
            DetailKernel {
                risk,
                node_name,
                fare,
                edge_name,
            },
            opts,
        )?;
        assert_eq!(result.paths.len(), 1);
        assert_eq!(result.paths[0].state, 9);
        let fare = <E as ColumnStore<u64>>::column(graph.edge_columns(), "fare")?;
        let node_name = <N as ColumnStore<String>>::column(graph.node_columns(), "name")?;
        assert_eq!(
            graph.edge_row(result.paths[0].edges[0].id)?.get(&fare)?,
            Some(10)
        );
        assert_eq!(
            graph
                .node_row(result.paths[0].nodes[1].id)?
                .get_ref(&node_name)?,
            Some("one")
        );
        Ok(())
    }
    struct NameKernel<C>(C);
    impl<C: ColumnRef<str>> Kernel for NameKernel<C> {
        type Node = ();
        type Edge = ();
        type State = usize;
        type Error = GraphError;
        fn initial_state(&self, _: &StartCtx<'_, (), ()>) -> Result<usize, GraphError> {
            Ok(0)
        }
        fn transition(
            &self,
            cx: &EdgeCtx<'_, '_, (), (), usize>,
        ) -> Result<Transition<usize>, GraphError> {
            Ok(match cx.edge_field_ref(&self.0)? {
                Some("a") => Transition::Complete(*cx.state() + 1),
                _ => Transition::Reject,
            })
        }
    }
    fn run_name<'a, N: ColumnRows + Sync, E: ColumnRows + ColumnStore<String> + Sync>(
        graph: &'a Graph<super::super::Native<'_, ColumnPayloads<N, E>>>,
    ) -> Result<Vec<usize>, GraphError>
    where
        E::Bound<'a>: ColumnRef<str> + Sync,
    {
        let result = graph
            .search(
                NameKernel(graph.edge_columns().column("name")?),
                SearchOptions {
                    start_nodes: vec![NodeId(0)],
                    max_depth: Some(1),
                    parallel: false,
                    ..SearchOptions::default()
                },
            )
            .map_err(GraphError::message)?;
        Ok(result.paths.iter().map(|p| p.state).collect())
    }
    fn tables() -> (RecordBatch, RecordBatch) {
        let n_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("risk", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let e_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("src", DataType::UInt64, false),
            Field::new("dest", DataType::UInt64, false),
            Field::new("fare", DataType::UInt64, true),
            Field::new("name", DataType::Utf8, false),
        ]));
        let nodes = RecordBatch::try_new(
            n_schema,
            vec![
                Arc::new(UInt64Array::from(vec![0, 1, 2])) as ArrayRef,
                Arc::new(Int64Array::from(vec![-1, 0, 1])),
                Arc::new(StringArray::from(vec!["zero", "one", "two"])),
            ],
        )
        .unwrap();
        let edges = RecordBatch::try_new(
            e_schema,
            vec![
                Arc::new(UInt64Array::from(vec![0, 1])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![0, 0])),
                Arc::new(UInt64Array::from(vec![1, 2])),
                Arc::new(UInt64Array::from(vec![Some(10), None])),
                Arc::new(StringArray::from(vec!["a", "b"])),
            ],
        )
        .unwrap();
        (nodes, edges)
    }
    #[test]
    fn serial_custom_columns_and_state_need_not_be_thread_safe() -> Result<(), GraphError> {
        use std::rc::Rc;
        struct LocalColumns(Vec<Rc<String>>);
        struct LocalColumn<'a>(&'a [Rc<String>]);
        impl ColumnRows for LocalColumns {
            fn row_count(&self) -> usize {
                self.0.len()
            }
        }
        impl ColumnStore<String> for LocalColumns {
            type Bound<'a> = LocalColumn<'a>;
            fn column(&self, name: &str) -> Result<Self::Bound<'_>, GraphError> {
                if name != "name" {
                    return Err(GraphError::message("missing column"));
                }
                Ok(LocalColumn(&self.0))
            }
        }
        impl ColumnRef<str> for LocalColumn<'_> {
            fn get_ref(&self, row: usize) -> Result<Option<&str>, GraphError> {
                self.0
                    .get(row)
                    .map(|value| Some(value.as_str()))
                    .ok_or_else(|| GraphError::message("column row out of range"))
            }
        }
        struct LocalKernel<C>(C);
        impl<C: ColumnRef<str>> Kernel for LocalKernel<C> {
            type Node = ();
            type Edge = ();
            type State = Rc<usize>;
            type Error = GraphError;
            fn initial_state(&self, _: &StartCtx<'_, (), ()>) -> Result<Self::State, GraphError> {
                Ok(Rc::new(0))
            }
            fn transition(
                &self,
                cx: &EdgeCtx<'_, '_, (), (), Self::State>,
            ) -> Result<Transition<Self::State>, GraphError> {
                Ok(if cx.edge_field_ref(&self.0)? == Some("bus") {
                    Transition::Complete(Rc::new(**cx.state() + 1))
                } else {
                    Transition::Reject
                })
            }
        }
        let topology = Graph::<()>::from_parts([(), ()], [(0usize, 1usize)])?;
        let graph = topology.with_columns(
            NativeColumns::new(2),
            LocalColumns(vec![Rc::new("bus".to_owned())]),
        )?;
        let options = SearchOptions {
            start_nodes: vec![NodeId(0)],
            max_depth: Some(1),
            ..SearchOptions::default()
        };
        let result = super::super::search(
            &graph,
            LocalKernel(graph.edge_columns().column("name")?),
            options.clone(),
        )
        .map_err(GraphError::message)?;
        assert_eq!(*result.paths[0].state, 1);
        let batches = super::super::search_batches(
            &graph,
            LocalKernel(graph.edge_columns().column("name")?),
            options,
            1,
        )?
        .collect::<Result<Vec<_>, _>>()
        .map_err(GraphError::message)?;
        assert_eq!(*batches[0][0].state, 1);
        // graph.search(...) does not compile with this kernel/store/state: its
        // K: Sync, P: Sync, and K::State: Send + Sync bounds remain required.
        Ok(())
    }
    #[test]
    fn generic_borrowed_columns() -> Result<(), GraphError> {
        #[derive(Debug, PartialEq)]
        struct NonClone(u64);
        let mut native = NativeColumns::new(2);
        native.insert(
            "custom",
            vec![NonClone(7), NonClone(0)],
            Some(vec![true, false]),
        )?;
        native.insert(
            "name",
            vec!["alice".to_owned(), "".to_owned()],
            Some(vec![true, false]),
        )?;
        let custom = <NativeColumns as ColumnStore<NonClone>>::column(&native, "custom")?;
        assert_eq!(custom.get_ref(0)?, Some(&NonClone(7)));
        assert_eq!(custom.get_ref(1)?, None);
        assert!(custom.get_ref(2).is_err());
        assert!(<NativeColumns as ColumnStore<NonClone>>::column(&native, "missing").is_err());
        assert!(<NativeColumns as ColumnStore<NonClone>>::column(&native, "name").is_err());
        fn check_names<'a, S: ColumnStore<String>>(s: &'a S) -> Result<(), GraphError>
        where
            S::Bound<'a>: ColumnRef<str>,
        {
            let col = s.column("name")?;
            assert_eq!(col.get_ref(0)?, Some("alice"));
            assert_eq!(col.get_ref(1)?, None);
            assert!(col.get_ref(2).is_err());
            Ok(())
        }
        check_names(&native)?;
        let arrow = ArrowColumns::new(
            RecordBatch::try_from_iter([(
                "name",
                Arc::new(StringArray::from(vec![Some("alice"), None])) as ArrayRef,
            )])
            .unwrap(),
        );
        check_names(&arrow)?;
        assert!(arrow.array("missing").is_err());
        assert_eq!(arrow.array("name")?.len(), 2);
        Ok(())
    }
    #[test]
    fn arrow_primitive_columns_bind_exact_types_and_preserve_nulls() -> Result<(), GraphError> {
        macro_rules! check {
            ($t:ty, $array:ty, $value:expr) => {{
                let array: ArrayRef = Arc::new(<$array>::from(vec![Some($value), None]));
                let batch = RecordBatch::try_from_iter([("v", array)]).unwrap();
                let store = ArrowColumns::new(batch);
                let column = <ArrowColumns as ColumnStore<$t>>::column(&store, "v")?;
                assert_eq!(column.get(0)?, Some($value));
                assert_eq!(column.get(1)?, None);
                assert!(column.get(2).is_err());
            }};
        }
        check!(u8, UInt8Array, 1u8);
        check!(u16, UInt16Array, 2u16);
        check!(u32, UInt32Array, 3u32);
        check!(u64, UInt64Array, 4u64);
        check!(i8, Int8Array, -1i8);
        check!(i16, Int16Array, -2i16);
        check!(i32, Int32Array, -3i32);
        check!(i64, Int64Array, -4i64);
        check!(f32, Float32Array, 1.5f32);
        check!(f64, Float64Array, 2.5f64);
        check!(bool, BooleanArray, true);
        for array in [
            Arc::new(StringArray::from(vec![Some("hello"), None])) as ArrayRef,
            Arc::new(LargeStringArray::from(vec![Some("hello"), None])) as ArrayRef,
            Arc::new(StringViewArray::from(vec![Some("hello"), None])) as ArrayRef,
        ] {
            let store = ArrowColumns::new(RecordBatch::try_from_iter([("v", array)]).unwrap());
            let column = <ArrowColumns as ColumnStore<String>>::column(&store, "v")?;
            assert_eq!(column.get_ref(0)?, Some("hello"));
            assert_eq!(column.get_ref(1)?, None);
        }
        #[derive(Debug, PartialEq)]
        struct Custom(u64);
        impl ArrowValue for Custom {
            type Bound<'a> = &'a UInt64Array;
            fn bind(array: &dyn Array) -> Option<Self::Bound<'_>> {
                array.as_any().downcast_ref()
            }
            fn len(array: &Self::Bound<'_>) -> usize {
                array.len()
            }
            fn is_null(array: &Self::Bound<'_>, row: usize) -> bool {
                array.is_null(row)
            }
            fn value(array: &Self::Bound<'_>, row: usize) -> Self {
                Self(array.value(row))
            }
        }
        let store = ArrowColumns::new(
            RecordBatch::try_from_iter([("v", Arc::new(UInt64Array::from(vec![7])) as ArrayRef)])
                .unwrap(),
        );
        assert_eq!(
            <ArrowColumns as ColumnStore<Custom>>::column(&store, "v")?.get(0)?,
            Some(Custom(7))
        );
        let mut native = NativeColumns::new(1);
        native.insert("v", vec![Custom(7)], None)?;
        assert_eq!(
            <NativeColumns as ColumnStore<Custom>>::column(&native, "v")?.get_ref(0)?,
            Some(&Custom(7))
        );
        let nested =
            arrow::array::ListArray::from_iter_primitive::<arrow::datatypes::Int32Type, _, _>([
                Some(vec![Some(1)]),
            ]);
        let store = ArrowColumns::new(
            RecordBatch::try_from_iter([("v", Arc::new(nested) as ArrayRef)]).unwrap(),
        );
        assert!(<ArrowColumns as ColumnStore<u64>>::column(&store, "v").is_err());
        Ok(())
    }

    #[test]
    fn native_arrow_and_parquet_share_bound_kernel() -> Result<(), Box<dyn std::error::Error>> {
        let mut nodes = NativeColumns::new(3);
        nodes.insert("risk", vec![-1i64, 0, 1], None)?;
        nodes.insert(
            "name",
            vec!["zero".to_string(), "one".to_string(), "two".to_string()],
            None,
        )?;
        let mut edges = NativeColumns::new(2);
        edges.insert("fare", vec![10u64, 0], Some(vec![true, false]))?;
        edges.insert("name", vec!["a".to_string(), "b".to_string()], None)?;
        assert!(<NativeColumns as ColumnStore<u64>>::column(&edges, "name").is_err());
        assert!(<NativeColumns as ColumnStore<u64>>::column(&edges, "missing").is_err());
        assert!(
            <NativeColumns as ColumnStore<u64>>::column(&edges, "fare")?
                .get(2)
                .is_err()
        );
        let topology = Graph::<()>::from_parts([(), (), ()], [(0usize, 1usize), (0usize, 2usize)])?;
        let native = topology.with_columns(nodes, edges)?;
        let (n, e) = tables();
        let arrow_graph = Graph::<()>::from_arrow(n.clone(), e.clone())?;
        let arrow = arrow_graph.with_arrow_columns()?;
        assert!(<ArrowColumns as ColumnStore<u64>>::column(arrow.edge_columns(), "name").is_err());
        assert_eq!(
            <ArrowColumns as ColumnStore<String>>::column(arrow.edge_columns(), "name")?
                .get_ref(0)?,
            Some("a")
        );
        assert_eq!(
            <NativeColumns as ColumnStore<String>>::column(native.edge_columns(), "name")?
                .get_ref(0)?,
            Some("a")
        );
        assert_eq!(
            <ArrowColumns as ColumnStore<i64>>::column(arrow.node_columns(), "risk")?.get(0)?,
            Some(-1)
        );
        assert_eq!(native.edge_row(EdgeId(0))?.field::<u64>("fare")?, Some(10));
        assert_eq!(arrow.edge_row(EdgeId(1))?.field::<u64>("fare")?, None);
        let name = <ArrowColumns as ColumnStore<String>>::column(arrow.edge_columns(), "name")?;
        assert_eq!(arrow.edge_row(EdgeId(0))?.get_ref(&name)?, Some("a"));
        assert!(arrow.edge_row(EdgeId(2)).is_err());
        check_details(&native)?;
        check_details(&arrow)?;
        assert_eq!(run(&native)?, run(&arrow)?);
        assert_eq!(run_name(&native)?, vec![1]);
        assert_eq!(run_name(&native)?, run_name(&arrow)?);
        assert_eq!(run(&native)?, vec![(vec![0, 1], vec![0], 10)]);
        let options = SearchOptions {
            start_nodes: vec![NodeId(0); 512],
            max_depth: Some(1),
            parallel: true,
            ..SearchOptions::default()
        };
        let parallel = native.search(
            FareKernel(native.edge_columns().column("fare")?),
            options.clone(),
        )?;
        assert_eq!(parallel.paths.len(), 512);
        assert!(parallel.stats.parallel_edges > 0);
        assert!(parallel.paths.iter().all(|path| path.state == 10));
        let batches = native
            .search_batches(
                FareKernel(native.edge_columns().column("fare")?),
                options,
                1,
            )?
            .collect::<Result<Vec<_>, _>>()?;
        let paths: Vec<_> = batches.into_iter().flatten().collect();
        assert_eq!(paths.len(), 512);
        assert!(paths.iter().all(|path| path.state == 10));
        let dir = std::env::temp_dir().join(format!("rxgraph-column-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let np = dir.join("nodes.parquet");
        let ep = dir.join("edges.parquet");
        for (path, batch) in [(&np, &n), (&ep, &e)] {
            let mut writer = parquet::arrow::ArrowWriter::try_new(
                std::fs::File::create(path)?,
                batch.schema(),
                None,
            )?;
            writer.write(batch)?;
            writer.close()?;
        }
        let parquet_graph = Graph::<()>::from_parquet(np, ep)?;
        let parquet = parquet_graph.with_arrow_columns()?;
        assert_eq!(run(&native)?, run(&parquet)?);
        assert_eq!(run_name(&native)?, run_name(&parquet)?);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
}
