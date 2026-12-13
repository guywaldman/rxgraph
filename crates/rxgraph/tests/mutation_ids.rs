use rxgraph::{Graph, GraphError, NodeId, native::GraphStore};
use std::{cell::Cell, rc::Rc, result::Result};

struct CountingStore {
    node_reads: Rc<Cell<usize>>,
    edge_reads: Rc<Cell<usize>>,
}
impl GraphStore for CountingStore {
    type Node = u32;
    type Edge = u32;
    fn node(&self, id: NodeId) -> Result<&u32, GraphError> {
        self.node_reads.set(self.node_reads.get() + 1);
        if id == NodeId(1) {
            return Err(GraphError::message("unavailable node"));
        }
        Ok(&42)
    }
    fn edge(&self, _: NodeId) -> Result<&u32, GraphError> {
        self.edge_reads.set(self.edge_reads.get() + 1);
        Ok(&7)
    }
}

#[test]
fn iterators_read_payloads_on_demand_and_propagate_errors() -> Result<(), GraphError> {
    let topology = Graph::from_parts([(), (), ()], [(1_usize, 0_usize), (1, 1)])?;
    let node_reads = Rc::new(Cell::new(0));
    let edge_reads = Rc::new(Cell::new(0));
    let graph = topology.with_store(CountingStore {
        node_reads: node_reads.clone(),
        edge_reads: edge_reads.clone(),
    })?;
    let mut nodes = graph.nodes();
    let node = nodes.next().unwrap()?;
    assert_eq!((node.id, node.payload), (NodeId(0), &42));
    assert!(nodes.next().unwrap().is_err());
    let mut edges = graph.edges();
    let edge = edges.next().unwrap()?;
    assert_eq!(
        (edge.id, edge.source, edge.destination, edge.payload),
        (NodeId(0), NodeId(1), NodeId(0), &7)
    );
    drop(nodes);
    drop(edges);
    assert_eq!(node_reads.get(), 2);
    assert_eq!(edge_reads.get(), 1);
    Ok(())
}

#[test]
fn iterators_expose_current_topology_and_payloads() -> Result<(), GraphError> {
    let mut graph = Graph::from_parts(
        ["one", "two", "isolated"],
        [(0_usize, 1_usize, 100), (1, 1, 200)],
    )?;
    assert_eq!(graph.add_edge(NodeId(1), NodeId(0), 300)?, NodeId(2));
    assert_eq!(
        graph
            .nodes()
            .map(|n| n.map(|n| (n.id, n.payload)))
            .collect::<Result<Vec<_>, _>>()?,
        [
            (NodeId(0), &"one"),
            (NodeId(1), &"two"),
            (NodeId(2), &"isolated")
        ]
    );
    assert_eq!(
        graph
            .edges()
            .map(|e| e.map(|e| (e.id, e.source, e.destination, e.payload)))
            .collect::<Result<Vec<_>, _>>()?,
        [
            (NodeId(0), NodeId(0), NodeId(1), &100),
            (NodeId(1), NodeId(1), NodeId(1), &200),
            (NodeId(2), NodeId(1), NodeId(0), &300)
        ]
    );
    Ok(())
}

#[test]
fn generated_ids_and_cached_values_follow_mutations() -> Result<(), GraphError> {
    let mut graph = Graph::<&str, u32>::new()?;
    let start = graph.add_node("start");
    let end = graph.add_node("end");
    assert_eq!((start, end), (NodeId(0), NodeId(1)));
    let edge = graph.add_edge(start, end, 7)?;
    assert_eq!(edge, NodeId(0));
    let cached = graph.cached("label", || Ok(*graph.node_at(start)?))?;
    assert_eq!(*cached, "start");
    assert_eq!(graph.remove_node(start)?, Some("start"));
    let refreshed = graph.cached("label", || Ok(*graph.node_at(NodeId(0))?))?;
    assert_eq!(*refreshed, "end");
    assert_eq!(graph.edge_count(), 0);
    assert!(graph.add_edge(NodeId(0), NodeId(99), 12).is_err());
    assert_eq!(graph.edge_count(), 0);
    Ok(())
}

#[test]
fn generated_ids_shift_after_removal() -> Result<(), GraphError> {
    let mut graph = Graph::from_parts([(), (), ()], [(0_usize, 1_usize, ()), (1, 2, ())])?;
    let node = graph.add_node(());
    assert_eq!(node, NodeId(3));
    let edge = graph.add_edge(NodeId(0), node, ())?;
    assert_eq!(edge, NodeId(2));
    assert!(graph.remove_edge(edge)?.is_some());
    assert!(graph.remove_node(node)?.is_some());
    assert_eq!(graph.add_node(()), NodeId(3));
    assert_eq!(graph.add_edge(NodeId(0), NodeId(1), ())?, NodeId(2));
    Ok(())
}

#[test]
fn batch_updates_are_atomic_and_append_rows() -> Result<(), GraphError> {
    let mut graph = Graph::from_parts([10, 20], [(0_usize, 1_usize, 3)])?;
    graph.extend(
        [30, 31],
        [(NodeId(1), NodeId(2), 4), (NodeId(2), NodeId(0), 5)],
    )?;
    assert_eq!((graph.node_count(), graph.edge_count()), (4, 3));
    assert_eq!(*graph.node_at(NodeId(1))?, 20);
    assert_eq!(*graph.node_at(NodeId(2))?, 30);
    assert_eq!(*graph.node_at(NodeId(3))?, 31);
    assert_eq!(*graph.edge_at(NodeId(1))?, 4);
    assert_eq!(
        graph.bfs(NodeId(1), None)?,
        [NodeId(1), NodeId(2), NodeId(0)]
    );
    assert!(graph.extend([40], [(NodeId(4), NodeId(99), 8)]).is_err());
    assert_eq!((graph.node_count(), graph.edge_count()), (4, 3));
    assert_eq!(*graph.node_at(NodeId(3))?, 31);
    Ok(())
}

#[test]
fn incremental_appends_preserve_order_and_invalidate_indexes() -> Result<(), GraphError> {
    let mut graph = Graph::<usize, usize>::new()?;
    for id in 0..8 {
        assert_eq!(graph.add_node(id), NodeId(id));
    }
    for (source, destination) in [(2, 4), (0, 2), (2, 3), (0, 1), (2, 4)] {
        graph.add_edge(
            NodeId(source),
            NodeId(destination),
            source * 10 + destination,
        )?;
    }
    assert_eq!(
        graph.bfs(NodeId(0), None)?,
        [NodeId(0), NodeId(2), NodeId(1), NodeId(4), NodeId(3)]
    );
    assert_eq!(
        graph.in_degrees().map(|(_, d)| d).collect::<Vec<_>>(),
        [0, 1, 1, 1, 2, 0, 0, 0]
    );
    // These appends follow reads that materialized the old CSR and its indexes.
    let node = graph.add_node(8);
    graph.add_edge(NodeId(2), node, 28)?;
    graph.add_edge(node, NodeId(0), 80)?;
    assert_eq!(
        graph.bfs(NodeId(0), None)?,
        [NodeId(0), NodeId(2), NodeId(1), NodeId(4), NodeId(3), node]
    );
    assert_eq!(
        graph.in_degrees().map(|(_, d)| d).collect::<Vec<_>>(),
        [1, 1, 1, 1, 2, 0, 0, 0, 1]
    );
    assert_eq!(
        graph
            .edges()
            .map(|edge| edge.map(|edge| edge.id.0))
            .collect::<Result<Vec<_>, _>>()?,
        [1, 3, 0, 2, 4, 5, 6]
    );
    Ok(())
}
