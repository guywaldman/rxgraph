use std::{
    cell::Cell,
    error::Error,
    result::Result,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use rxgraph::{
    EdgeCtx, GraphError, ImplicitGraph, Kernel, SearchError, SearchOptions, StartCtx, Transition,
    native::GraphStore,
};

struct Goal(u64);

impl Kernel for Goal {
    type Node = u64;
    type Edge = ();
    type State = ();
    type Error = GraphError;

    fn initial_state(&self, _: &StartCtx<'_, u64, ()>) -> Result<(), GraphError> {
        Ok(())
    }

    fn transition(&self, cx: &EdgeCtx<'_, '_, u64, (), ()>) -> Result<Transition<()>, GraphError> {
        Ok(if *cx.dest()? == self.0 {
            Transition::Complete(())
        } else {
            Transition::Continue(())
        })
    }
}

#[test]
fn generated_nodes_are_cached_and_references_survive_growth() -> Result<(), Box<dyn Error>> {
    let calls = Cell::new(0);
    let graph = ImplicitGraph::new(|&node: &u64| {
        calls.set(calls.get() + 1);
        Ok(vec![node + 1, 0])
    });
    let options = SearchOptions {
        max_depth: Some(50),
        ..Default::default()
    };
    graph.search_first([0], Goal(1), options.clone())?;
    let start = graph.node(rxgraph::NodeIndex(0))?;
    let first = graph.search_first([0], Goal(40), options.clone())?;
    assert_eq!(*first.path.unwrap().nodes.last().unwrap().payload, 40);
    assert_eq!(*start, 0);
    let count = calls.get();
    graph.search_first([0], Goal(40), options)?;
    assert_eq!(
        calls.get(),
        count,
        "neighbors must be reused across searches"
    );
    Ok(())
}

#[test]
fn generation_errors_can_be_retried_and_streams_remain_lazy() -> Result<(), Box<dyn Error>> {
    let calls = Cell::new(0);
    let graph = ImplicitGraph::new(|&node: &u64| {
        calls.set(calls.get() + 1);
        if calls.get() == 1 {
            Err(GraphError::message("temporary"))
        } else {
            Ok(vec![node + 1])
        }
    });
    let mut stream = graph.search_batches([0], Goal(1), SearchOptions::default(), 1)?;
    assert_eq!(calls.get(), 0);
    assert!(matches!(stream.next(), Some(Err(SearchError::Graph(_)))));
    assert!(stream.next().is_none());
    let result = graph.search_first([0], Goal(1), SearchOptions::default())?;
    assert_eq!(*result.path.unwrap().nodes.last().unwrap().payload, 1);
    assert_eq!(calls.get(), 2);
    Ok(())
}

#[test]
fn searches_accept_multiple_and_previously_unseen_start_values() -> Result<(), Box<dyn Error>> {
    let calls = Cell::new(0);
    let graph = ImplicitGraph::new(|&node: &u64| {
        calls.set(calls.get() + 1);
        Ok(vec![node + 1])
    });
    let options = SearchOptions {
        max_depth: Some(1),
        ..Default::default()
    };
    let result = graph.search_first([10, 100], Goal(101), options.clone())?;
    let path = result.path.unwrap();
    assert_eq!(
        path.nodes
            .iter()
            .map(|node| *node.payload)
            .collect::<Vec<_>>(),
        [100, 101]
    );
    let result = graph.search_first([10_000], Goal(10_001), options.clone())?;
    assert_eq!(*result.path.unwrap().nodes[0].payload, 10_000);
    let before = calls.get();
    let result = graph.search_first([], Goal(1), options)?;
    assert!(result.path.is_none());
    assert_eq!(calls.get(), before);
    let result = graph.search([0], Goal(1), SearchOptions::new([0_u64]));
    assert!(matches!(result, Err(SearchError::Graph(_))));
    Ok(())
}

#[test]
fn eager_and_streaming_search_return_paths_for_all_start_values() -> Result<(), Box<dyn Error>> {
    let graph = ImplicitGraph::new(|_: &u64| Ok(vec![42]));
    let options = SearchOptions {
        max_depth: Some(1),
        ..Default::default()
    };
    let eager = graph.search([10, 100], Goal(42), options.clone())?;
    let starts: Vec<_> = eager
        .paths
        .iter()
        .map(|path| *path.nodes[0].payload)
        .collect();
    assert_eq!(starts, [10, 100]);
    let stream = graph.search_batches([500, 600], Goal(42), options, 1)?;
    let paths = stream.collect::<Result<Vec<_>, _>>()?.concat();
    let starts: Vec<_> = paths.iter().map(|path| *path.nodes[0].payload).collect();
    assert_eq!(starts, [500, 600]);
    Ok(())
}

struct Edge(Arc<AtomicUsize>);
impl Drop for Edge {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

struct EdgeGoal;
impl Kernel for EdgeGoal {
    type Node = u64;
    type Edge = Edge;
    type State = ();
    type Error = GraphError;

    fn initial_state(&self, _: &StartCtx<'_, u64, Edge>) -> Result<(), GraphError> {
        Ok(())
    }

    fn transition(
        &self,
        cx: &EdgeCtx<'_, '_, u64, Edge, ()>,
    ) -> Result<Transition<()>, GraphError> {
        assert_eq!(cx.edge()?.0.load(Ordering::SeqCst), 0);
        Ok(if *cx.dest()? == 1 {
            Transition::Complete(())
        } else {
            Transition::Continue(())
        })
    }
}

#[test]
fn edge_payloads_are_stable_and_dropped_with_graph() -> Result<(), Box<dyn Error>> {
    let drops = Arc::new(AtomicUsize::new(0));
    {
        let graph = ImplicitGraph::with_edges(|&node: &u64| {
            Ok(if node == 0 {
                vec![(1, Edge(Arc::clone(&drops)))]
            } else {
                vec![]
            })
        });
        let path = graph
            .search_first([0], EdgeGoal, SearchOptions::default())?
            .path
            .unwrap();
        let outgoing = graph.outgoing(rxgraph::NodeIndex(0))?;
        let edge = graph.edge(outgoing[0].edge)?;
        assert!(Arc::ptr_eq(&edge.0, &drops));
        assert_eq!(graph.outgoing(rxgraph::NodeIndex(0))?.len(), 1);
        assert!(Arc::ptr_eq(&path.edges[0].payload.0, &drops));
        assert_eq!(drops.load(Ordering::SeqCst), 0);
    }
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    Ok(())
}
