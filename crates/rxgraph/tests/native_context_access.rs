use std::borrow::Cow;
use std::result::Result;

use anyhow::{Context, Result as AnyResult, ensure};
use arrow::array::record_batch;
use rxgraph::{
    EdgeIndex, Evaluation, Graph, GraphId, NodeIndex, SearchOptions, TargetOptions, Transition,
    native, plugin::ColumnarEdgeCtx as EdgeCtx, plugin::ColumnarKernel as Kernel,
    plugin::ColumnarTargetCtx as TargetCtx,
};

fn graph() -> AnyResult<Graph> {
    Ok(Graph::from_arrow(
        record_batch!(
            ("id", UInt64, [100, 101, 102]),
            ("value", UInt64, [10, 20, 30])
        )?,
        record_batch!(
            ("id", UInt64, [200, 201]),
            ("src", UInt64, [100, 101]),
            ("dest", UInt64, [101, 102]),
            ("cost", UInt64, [4, 7])
        )?,
    )?)
}

#[derive(Clone)]
struct TypedAccess {
    graph_backed: bool,
}

impl TypedAccess {
    fn check_start(&self, cx: &native::StartCtx<'_, u64, u64>) -> AnyResult<()> {
        ensure!(cx.graph().is_some() == self.graph_backed);
        ensure!(*cx.node_at(rxgraph::NodeIndex(2))? == 30);
        ensure!(*cx.node_at(102_u64)? == 30);
        ensure!(*cx.edge_at(rxgraph::EdgeIndex(1))? == 7);
        ensure!(*cx.edge_at(201_u64)? == 7);
        ensure!(cx.node_id_at(rxgraph::NodeIndex(2))? == Some(GraphId::U64(102)));
        ensure!(cx.node_at(rxgraph::NodeIndex(99)).is_err());
        ensure!(cx.edge_at(rxgraph::EdgeIndex(99)).is_err());
        Ok(())
    }

    fn check_edge<S>(&self, cx: &native::EdgeCtx<'_, '_, u64, u64, S>) -> AnyResult<()> {
        ensure!(cx.graph().is_some() == self.graph_backed);
        ensure!(*cx.node_at(rxgraph::NodeIndex(2))? == 30);
        ensure!(*cx.node_at(102_u64)? == 30);
        ensure!(*cx.edge_at(rxgraph::EdgeIndex(1))? == 7);
        ensure!(*cx.edge_at(201_u64)? == 7);
        ensure!(cx.node_id_at(rxgraph::NodeIndex(2))? == Some(GraphId::U64(102)));
        ensure!(cx.node_at(rxgraph::NodeIndex(99)).is_err());
        ensure!(cx.edge_at(rxgraph::EdgeIndex(99)).is_err());
        Ok(())
    }
}

impl native::Kernel for TypedAccess {
    type Node = u64;
    type Edge = u64;
    type State = u64;
    type Error = rxgraph::GraphError;

    fn initial_state(&self, cx: &native::StartCtx<'_, u64, u64>) -> Result<u64, Self::Error> {
        self.check_start(cx)?;
        Ok(0)
    }

    fn transition(
        &self,
        cx: &native::EdgeCtx<'_, '_, u64, u64, u64>,
    ) -> Result<Transition<u64>, Self::Error> {
        self.check_edge(cx)?;
        let value = cx.state() + cx.edge()?;
        Ok(if cx.dest_index() == rxgraph::NodeIndex(2) {
            Transition::Complete(value)
        } else {
            Transition::Continue(value)
        })
    }

    fn possible_targets<'a>(
        &'a self,
        cx: &native::TargetCtx<'a, u64, u64, u64>,
    ) -> Result<Option<Cow<'a, [NodeIndex]>>, Self::Error> {
        match cx {
            native::TargetCtx::Start { start, .. } => self.check_start(start)?,
            native::TargetCtx::Edge { edge, .. } => self.check_edge(edge)?,
        }
        Ok(Some(Cow::Borrowed(&[rxgraph::NodeIndex(2)])))
    }
}

struct Standalone {
    nodes: [u64; 3],
    edges: [u64; 2],
    outgoing: [Vec<native::OutgoingEdge>; 3],
}

impl native::GraphStore for Standalone {
    type Node = u64;
    type Edge = u64;

    fn node_index(&self, id: GraphId<'_>) -> Result<Option<NodeIndex>, rxgraph::GraphError> {
        Ok(match id {
            GraphId::U64(id @ 100..=102) => Some(rxgraph::NodeIndex((id - 100) as u32)),
            _ => None,
        })
    }

    fn edge_index(&self, id: GraphId<'_>) -> Result<Option<EdgeIndex>, rxgraph::GraphError> {
        Ok(match id {
            GraphId::U64(id @ 200..=201) => Some(EdgeIndex((id - 200) as u32)),
            _ => None,
        })
    }

    fn external_node(&self, id: NodeIndex) -> Result<Option<GraphId<'_>>, rxgraph::GraphError> {
        Ok(((usize::from(id)) < self.nodes.len()).then_some(GraphId::U64(u64::from(id) + 100)))
    }

    fn external_edge(&self, id: EdgeIndex) -> Result<Option<GraphId<'_>>, rxgraph::GraphError> {
        Ok(((usize::from(id)) < self.edges.len()).then_some(GraphId::U64(u64::from(id) + 200)))
    }

    fn dense_node_count(&self) -> Option<usize> {
        Some(self.nodes.len())
    }

    fn outgoing(&self, id: NodeIndex) -> Result<&[native::OutgoingEdge], rxgraph::GraphError> {
        Ok(self.outgoing.get(usize::from(id)).context("invalid node")?)
    }

    fn node(&self, id: NodeIndex) -> Result<&u64, rxgraph::GraphError> {
        self.nodes
            .get(usize::from(id))
            .context("invalid node")
            .map_err(Into::into)
    }

    fn edge(&self, id: EdgeIndex) -> Result<&u64, rxgraph::GraphError> {
        self.edges
            .get(usize::from(id))
            .context("invalid edge")
            .map_err(Into::into)
    }
}

fn check_native<G: native::GraphStore<Node = u64, Edge = u64>>(
    store: &G,
    backed: bool,
) -> AnyResult<()> {
    let kernel = TypedAccess {
        graph_backed: backed,
    };
    let run = SearchOptions {
        start_nodes: vec![100u64.into()],
        parallel: false,
        ..Default::default()
    };
    let baseline = native::search(store, kernel.clone(), run.clone())?;
    assert_eq!(baseline.paths.len(), 1);
    assert_eq!(baseline.paths[0].state, 11);
    let streamed = native::search_batches(store, kernel.clone(), run.clone(), 1)?
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    assert_eq!(streamed, baseline.paths);
    for evaluation in [Evaluation::Incremental, Evaluation::Lazy] {
        let options = TargetOptions {
            evaluation,
            reverse: true,
            release_expanded: true,
        };
        let actual = native::search(
            store,
            kernel.clone(),
            run.clone().with_optimizations(options),
        )?;
        assert_eq!(actual.paths, baseline.paths);
        let paths = native::search_batches(
            store,
            kernel.clone(),
            run.clone().with_optimizations(options),
            1,
        )?
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        assert_eq!(paths, baseline.paths);
    }
    Ok(())
}

#[test]
fn native_contexts_access_arbitrary_rows_in_graph_and_standalone_stores() -> AnyResult<()> {
    let graph = graph()?;
    let nodes = [10, 20, 30];
    let edges = [4, 7];
    let store = graph.with_store((nodes.as_slice(), edges.as_slice()))?;
    assert_eq!(*store.node_at(102_u64)?, 30);
    assert_eq!(*store.node_at(NodeIndex(2))?, 30);
    assert_eq!(*store.edge_at(201_u64)?, 7);
    assert_eq!(*store.edge_at(EdgeIndex(1))?, 7);
    check_native(&store, true)?;
    let store = Standalone {
        nodes,
        edges,
        outgoing: [
            vec![native::OutgoingEdge {
                edge: rxgraph::EdgeIndex(0),
                dest: rxgraph::NodeIndex(1),
            }],
            vec![native::OutgoingEdge {
                edge: rxgraph::EdgeIndex(1),
                dest: rxgraph::NodeIndex(2),
            }],
            vec![],
        ],
    };
    check_native(&store, false)
}

struct UntypedAccess;

fn check_graph_rows(graph: &Graph) -> AnyResult<()> {
    ensure!(graph.node_at(rxgraph::NodeIndex(2))?.u64("value")? == Some(30));
    ensure!(graph.edge_at(rxgraph::EdgeIndex(1))?.u64("cost")? == Some(7));
    ensure!(graph.node_id_at(rxgraph::NodeIndex(2)) == Some(GraphId::U64(102)));
    ensure!(graph.node_id_at(rxgraph::NodeIndex(99)).is_none());
    ensure!(graph.node_at(rxgraph::NodeIndex(99)).is_err());
    ensure!(graph.edge_at(rxgraph::EdgeIndex(99)).is_err());
    Ok(())
}

impl Kernel for UntypedAccess {
    type State = u64;
    fn initial_state(&self, graph: &Graph, _: NodeIndex) -> Result<u64, rxgraph::GraphError> {
        check_graph_rows(graph)?;
        Ok(0)
    }
    fn transition(&self, cx: &EdgeCtx<'_, u64>) -> Result<Transition<u64>, rxgraph::GraphError> {
        check_graph_rows(cx.graph())?;
        let state = cx.state() + cx.edge_u64("cost")?.unwrap();
        Ok(if cx.dest_index() == rxgraph::NodeIndex(2) {
            Transition::Complete(state)
        } else {
            Transition::Continue(state)
        })
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &TargetCtx<'_, u64>,
    ) -> Result<Option<Cow<'a, [NodeIndex]>>, rxgraph::GraphError> {
        match cx {
            TargetCtx::Start { graph, .. } => check_graph_rows(graph)?,
            TargetCtx::Edge { edge, .. } => check_graph_rows(edge.graph())?,
        }
        Ok(Some(Cow::Borrowed(&[rxgraph::NodeIndex(2)])))
    }
}

#[test]
fn untyped_kernels_access_arbitrary_rows_in_search_and_stream() -> AnyResult<()> {
    let graph = graph()?;
    let run = SearchOptions {
        start_nodes: vec![100u64.into()],
        parallel: false,
        ..Default::default()
    };
    let baseline = graph.search(UntypedAccess, run.clone())?;
    assert_eq!(baseline.paths[0].state, 11);
    let streamed = graph
        .search_batches(UntypedAccess, run.clone(), 1)?
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    assert_eq!(streamed, baseline.paths);
    for evaluation in [Evaluation::Incremental, Evaluation::Lazy] {
        let options = TargetOptions {
            evaluation,
            reverse: true,
            release_expanded: true,
        };
        let result = graph.search(UntypedAccess, run.clone().with_optimizations(options))?;
        assert_eq!(result.paths, baseline.paths);
        let paths = graph
            .search_batches(UntypedAccess, run.clone().with_optimizations(options), 1)?
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        assert_eq!(paths, baseline.paths);
    }
    Ok(())
}
