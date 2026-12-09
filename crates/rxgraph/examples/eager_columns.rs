//! Use the same stateful kernel with native or Arrow/Parquet columns.
use rxgraph::{
    ColumnarGraph, EdgeCtx, GraphError, Kernel, NodeId, SearchOptions, StartCtx, Transition,
    native::{Column, ColumnStore, NativeColumns},
};

#[derive(Clone, Debug, PartialEq)]
struct State {
    spent: u64,
    exposure: u64,
}

struct RouteKernel<N, E> {
    risk: N,
    fare: E,
}
impl<N: Column<u64>, E: Column<u64>> Kernel for RouteKernel<N, E> {
    type Node = ();
    type Edge = ();
    type State = State;
    type Error = GraphError;

    fn initial_state(&self, _: &StartCtx<'_, (), ()>) -> Result<State, GraphError> {
        Ok(State {
            spent: 0,
            exposure: 0,
        })
    }

    fn transition(
        &self,
        cx: &EdgeCtx<'_, '_, (), (), State>,
    ) -> Result<Transition<State>, GraphError> {
        let (Some(src), Some(dest), Some(fare)) = (
            cx.src_field(&self.risk)?,
            cx.dest_field(&self.risk)?,
            cx.edge_field(&self.fare)?,
        ) else {
            return Ok(Transition::Reject);
        };
        let next = State {
            spent: cx.state().spent + fare,
            exposure: cx.state().exposure + src + dest,
        };
        Ok(if next.spent > 20 {
            Transition::Reject
        } else if cx.depth() == 2 {
            Transition::Complete(next)
        } else {
            Transition::Continue(next)
        })
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let topology = ColumnarGraph::from_parts([(), (), ()], [(0_usize, 1_usize), (1, 2)])?;
    let mut nodes = NativeColumns::new(3);
    nodes.insert("risk", vec![1_u64, 2, 3], None)?;
    let mut edges = NativeColumns::new(2);
    edges.insert("fare", vec![7_u64, 5], None)?;
    let graph = topology.with_columns(nodes, edges)?;
    // Bind once. These fields can also come from with_arrow_columns().
    let kernel = RouteKernel {
        risk: graph.node_columns().column("risk")?,
        fare: graph.edge_columns().column("fare")?,
    };
    let result = graph.search(
        kernel,
        SearchOptions {
            start_nodes: vec![NodeId(0)],
            ..SearchOptions::default()
        },
    )?;
    assert_eq!(
        result.paths[0].state,
        State {
            spent: 12,
            exposure: 8
        }
    );
    Ok(())
}
