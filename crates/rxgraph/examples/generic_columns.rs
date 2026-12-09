//! One borrowed-value kernel over native and Arrow-backed columns.
use arrow::{
    array::{ArrayRef, StringArray, UInt64Array},
    record_batch::RecordBatch,
};
use rxgraph::{
    ColumnarGraph, EdgeCtx, GraphError, GraphStorage, Kernel, NodeId, SearchOptions, StartCtx,
    Transition,
    native::{ColumnPayloads, ColumnRef, ColumnRows, ColumnStore, Native, NativeColumns},
};
use std::sync::Arc;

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
            Some("bus") => Transition::Complete(*cx.state() + 1),
            _ => Transition::Reject,
        })
    }
}
fn run<'a, N: ColumnRows + Sync, E: ColumnRows + ColumnStore<String> + Sync>(
    graph: &'a GraphStorage<Native<'_, ColumnPayloads<N, E>>>,
) -> Result<Vec<usize>, GraphError>
where
    E::Bound<'a>: ColumnRef<str> + Sync,
{
    let kernel = NameKernel(graph.edge_columns().column("name")?);
    let result = graph
        .search(
            kernel,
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
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let topology = ColumnarGraph::from_parts([(), ()], [(0_usize, 1_usize)])?;
    let nodes = NativeColumns::new(2);
    let mut edges = NativeColumns::new(1);
    edges.insert("name", vec!["bus".to_owned()], None)?;
    let native = topology.with_columns(nodes, edges)?;
    let nodes =
        RecordBatch::try_from_iter([("id", Arc::new(UInt64Array::from(vec![0, 1])) as ArrayRef)])?;
    let edges = RecordBatch::try_from_iter([
        ("id", Arc::new(UInt64Array::from(vec![0])) as ArrayRef),
        ("src", Arc::new(UInt64Array::from(vec![0])) as ArrayRef),
        ("dest", Arc::new(UInt64Array::from(vec![1])) as ArrayRef),
        ("name", Arc::new(StringArray::from(vec!["bus"])) as ArrayRef),
    ])?;
    let arrow_graph = ColumnarGraph::from_arrow(nodes, edges)?;
    let arrow = arrow_graph.with_arrow_columns()?;
    assert_eq!(run(&native)?, vec![1]);
    assert_eq!(run(&native)?, run(&arrow)?);
    Ok(())
}
