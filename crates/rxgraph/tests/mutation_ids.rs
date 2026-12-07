use std::result::Result;

use rxgraph::{Graph, GraphError, GraphErrorKind, GraphId, OwnedGraphId, native::GraphStore};
use std::cell::Cell;
use std::rc::Rc;

struct CountingStore {
    node_reads: Rc<Cell<usize>>,
    edge_reads: Rc<Cell<usize>>,
}

impl GraphStore for CountingStore {
    type Node = u32;
    type Edge = u32;

    fn node(&self, id: u32) -> Result<&u32, GraphError> {
        self.node_reads.set(self.node_reads.get() + 1);
        if id == 1 {
            return Err(GraphError::message("unavailable node"));
        }
        Ok(&42)
    }

    fn edge(&self, _: u32) -> Result<&u32, GraphError> {
        self.edge_reads.set(self.edge_reads.get() + 1);
        Ok(&7)
    }
}

#[test]
fn iterators_read_payloads_on_demand_and_propagate_errors() -> Result<(), GraphError> {
    let topology = Graph::from_topology([10_u64, 20, 30], [(5, 20, 10), (6, 20, 20)])?;
    let node_reads = Rc::new(Cell::new(0));
    let edge_reads = Rc::new(Cell::new(0));
    let store = CountingStore {
        node_reads: node_reads.clone(),
        edge_reads: edge_reads.clone(),
    };
    let graph = topology.with_store(store)?;
    let mut nodes = graph.nodes();
    let node = nodes.next().unwrap()?;
    assert_eq!((node.id, node.payload), (GraphId::U64(10), &42));
    assert!(nodes.next().unwrap().is_err());
    let mut edges = graph.edges();
    let edge = edges.next().unwrap()?;
    assert_eq!(
        (edge.id, edge.source, edge.destination, edge.payload),
        (GraphId::U64(5), GraphId::U64(20), GraphId::U64(10), &7)
    );
    assert_eq!(graph.node_count(), 3);
    // The third node and second edge have not been loaded.
    drop(nodes);
    drop(edges);
    assert_eq!(node_reads.get(), 2);
    assert_eq!(edge_reads.get(), 1);
    Ok(())
}

#[test]
fn iterators_expose_current_topology_and_payloads() -> Result<(), GraphError> {
    let mut graph = Graph::from_parts(
        [(1_u64, "one"), (2, "two"), (3, "isolated")],
        [(7, 1, 2, 100), (8, 2, 2, 200)],
    )?;
    graph.add_edge(Some(7_u64.into()), 2_u64, 1_u64, 300)?;
    assert_eq!(
        graph
            .nodes()
            .map(|node| node.map(|node| (node.id, node.payload)))
            .collect::<Result<Vec<_>, _>>()?,
        vec![
            (GraphId::U64(1), &"one"),
            (GraphId::U64(2), &"two"),
            (GraphId::U64(3), &"isolated")
        ]
    );
    assert_eq!(
        graph
            .edges()
            .map(|edge| edge.map(|edge| (edge.id, edge.source, edge.destination, edge.payload)))
            .collect::<Result<Vec<_>, _>>()?,
        vec![
            (GraphId::U64(7), GraphId::U64(2), GraphId::U64(1), &300),
            (GraphId::U64(8), GraphId::U64(2), GraphId::U64(2), &200)
        ]
    );
    Ok(())
}

#[test]
fn generated_ids_can_be_used_and_replacement_rewires_edges() -> Result<(), GraphError> {
    let mut graph = Graph::new::<&str, u32>()?;
    let start = graph.add_node(None, "start");
    let end = graph.add_node(None, "end");
    assert_eq!(start, OwnedGraphId::U64(0));
    assert_eq!(end, OwnedGraphId::U64(1));
    let edge = graph.add_edge(None, start.clone(), end.clone(), 7)?;
    assert_eq!(edge, OwnedGraphId::U64(0));
    let internal = graph.internal_node_id(start.clone()).unwrap();
    let cached = graph.cached("label", || Ok(*graph.node(internal)?))?;
    assert_eq!(*cached, "start");
    assert_eq!(graph.add_node(Some(start.clone()), "updated"), start);
    let refreshed = graph.cached("label", || Ok(*graph.node(internal)?))?;
    assert_eq!(*refreshed, "updated");
    assert_eq!(graph.node_count(), 2);
    assert_eq!(
        graph.add_edge(Some(edge.clone()), end.clone(), start.clone(), 11)?,
        edge
    );
    assert_eq!(graph.edge_count(), 1);
    assert_eq!(*graph.edge(0)?, 11);
    assert_eq!(graph.shortest_path(start.clone(), end.clone())?, None);
    assert_eq!(
        graph.shortest_path(end.clone(), start.clone())?,
        Some(vec![GraphId::U64(1), GraphId::U64(0)])
    );
    let error = graph.add_edge(None, start, 99_u64, 12).unwrap_err();
    assert_eq!(error.kind(), GraphErrorKind::InvalidInput);
    assert_eq!(graph.edge_count(), 1);
    Ok(())
}

#[test]
fn generated_ids_skip_existing_ids_and_survive_mutations() -> Result<(), GraphError> {
    let mut graph = Graph::from_parts(
        [(0_u64, ()), (1, ()), (2, ())],
        [(0, 0, 1, ()), (1, 1, 2, ())],
    )?;
    let node = graph.add_node(None, ());
    assert_eq!(node, OwnedGraphId::U64(3));
    let edge = graph.add_edge(None, 0_u64, node.clone(), ())?;
    assert_eq!(edge, OwnedGraphId::U64(2));
    assert!(graph.remove_edge(edge.clone())?.is_some());
    assert!(graph.remove_node(node.clone())?.is_some());
    assert_eq!(graph.add_node(None, ()), OwnedGraphId::U64(4));
    assert_eq!(
        graph.add_edge(None, 0_u64, 1_u64, ())?,
        OwnedGraphId::U64(3)
    );
    Ok(())
}

#[test]
fn generated_ids_follow_string_graphs_and_allow_maximum_explicit_ids() -> Result<(), GraphError> {
    let mut graph = Graph::new::<(), ()>()?;
    assert_eq!(
        graph.add_node(Some("0".into()), ()),
        OwnedGraphId::from("0")
    );
    let next = graph.add_node(None, ());
    assert_eq!(next, OwnedGraphId::from("1"));
    assert_eq!(
        graph.add_edge(Some("9".into()), "0", next.clone(), ())?,
        OwnedGraphId::from("9")
    );
    assert_eq!(
        graph.add_edge(None, "0", next, ())?,
        OwnedGraphId::from("10")
    );
    let mut numeric = Graph::new::<(), ()>()?;
    numeric.add_node(Some(u64::MAX.into()), ());
    assert_eq!(numeric.add_node(None, ()), OwnedGraphId::U64(0));
    Ok(())
}

#[test]
fn invalid_explicit_node_id_panics_without_mutating_the_graph() -> Result<(), GraphError> {
    let mut graph = Graph::new::<u32, ()>()?;
    graph.add_node(None, 1);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        graph.add_node(Some("wrong-type".into()), 2);
    }));
    assert!(result.is_err());
    assert_eq!(graph.node_count(), 1);
    assert_eq!(*graph.node(0)?, 1);
    Ok(())
}
