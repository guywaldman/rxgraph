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
    let graph = ImplicitGraph::new(0_u64, |&node| {
        calls.set(calls.get() + 1);
        Ok(vec![node + 1, 0])
    });
    let start = graph.node(0)?;
    let options = SearchOptions {
        max_depth: Some(50),
        ..Default::default()
    };
    let first = graph.search_first(Goal(40), options.clone())?;
    assert_eq!(*first.path.unwrap().nodes.last().unwrap().payload, 40);
    assert_eq!(*start, 0);
    let count = calls.get();
    graph.search_first(Goal(40), options)?;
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
    let graph = ImplicitGraph::new(0_u64, |&node| {
        calls.set(calls.get() + 1);
        if calls.get() == 1 {
            Err(GraphError::message("temporary"))
        } else {
            Ok(vec![node + 1])
        }
    });
    let mut stream = graph.search_batches(Goal(1), SearchOptions::default(), 1)?;
    assert_eq!(calls.get(), 0);
    assert!(matches!(stream.next(), Some(Err(SearchError::Graph(_)))));
    assert!(stream.next().is_none());
    let result = graph.search_first(Goal(1), SearchOptions::default())?;
    assert_eq!(*result.path.unwrap().nodes.last().unwrap().payload, 1);
    assert_eq!(calls.get(), 2);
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
        let graph = ImplicitGraph::with_edges(0_u64, |&node| {
            Ok(if node == 0 {
                vec![(1, Edge(Arc::clone(&drops)))]
            } else {
                vec![]
            })
        });
        let outgoing = graph.outgoing(0)?;
        let edge = graph.edge(outgoing[0].edge)?;
        assert!(Arc::ptr_eq(&edge.0, &drops));
        assert_eq!(graph.outgoing(0)?.len(), 1);
        let path = graph
            .search_first(EdgeGoal, SearchOptions::default())?
            .path
            .unwrap();
        assert!(Arc::ptr_eq(&path.edges[0].payload.0, &drops));
        assert_eq!(drops.load(Ordering::SeqCst), 0);
    }
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    Ok(())
}
