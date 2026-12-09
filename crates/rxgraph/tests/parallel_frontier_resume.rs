use rxgraph::plugin::{ColumnarEdgeCtx, ColumnarKernel};
use rxgraph::{
    ColumnarGraph, Graph, GraphError, NodeId, SearchOptions, Transition, TraversalStrategy,
};
use std::error::Error;

struct Complete;
impl ColumnarKernel for Complete {
    type State = usize;
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<usize, GraphError> {
        Ok(0)
    }
    fn transition(&self, cx: &ColumnarEdgeCtx<'_, usize>) -> Result<Transition<usize>, GraphError> {
        Ok(Transition::Complete(cx.state() + 1))
    }
}

#[test]
fn parallel_batches_resume_partially_expanded_parent() -> Result<(), Box<dyn Error>> {
    let count = 10_000;
    let graph: ColumnarGraph = Graph::from_parts(
        std::iter::repeat_n((), count + 1),
        (1..=count).map(|n| (0_usize, n)),
    )?;
    let run = SearchOptions {
        start_nodes: vec![NodeId(0)],
        strategy: TraversalStrategy::BreadthFirst,
        parallel: true,
        intermediate_states: true,
        ..Default::default()
    };
    let mut stream = graph.search_batches(Complete, run, 257)?;
    let mut seen = 0;
    while let Some(batch) = stream.next() {
        for path in batch? {
            seen += 1;
            assert_eq!(path.nodes, [NodeId(0), NodeId(seen)]);
            assert_eq!(path.intermediate_states, Some(vec![0, 1]));
        }
    }
    assert_eq!(seen, count);
    assert_eq!(stream.stats().evaluated_edges, count);
    assert!(stream.stats().parallel_edges > 0);
    Ok(())
}
