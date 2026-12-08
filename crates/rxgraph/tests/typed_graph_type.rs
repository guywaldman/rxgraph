use rxgraph::{ColumnarGraph, Graph, GraphError, NodeId};

struct Network {
    graph: Graph<String, u32>,
}

#[test]
fn typed_graphs_can_be_stored_directly() -> Result<(), GraphError> {
    let mut network = Network {
        graph: Graph::new()?,
    };
    let home = network.graph.add_node("Home".to_owned());
    let airport = network.graph.add_node("Airport".to_owned());
    network.graph.add_edge(home, airport, 12)?;
    assert_eq!(network.graph.node_at(home)?, "Home");
    assert_eq!(network.graph.edge_at(NodeId(0))?, &12);
    assert_eq!(
        network.graph.shortest_path(home, airport)?,
        Some(vec![home, airport])
    );

    let graph: Graph<String, u32> = Graph::from_parts(
        ["Home".to_owned(), "Airport".to_owned()],
        [(0_usize, 1_usize, 12)],
    )?;
    assert_eq!(graph.edge_at(NodeId(0))?, &12);
    let graph =
        Graph::<String, u32>::from_parts(["Home".to_owned()], [] as [(usize, usize, u32); 0])?;
    assert_eq!(graph.node_count(), 1);
    let graph = Graph::<(), ()>::new()?;
    assert_eq!(graph.node_count(), 0);

    let topology: ColumnarGraph = Graph::from_parts([(), ()], [(0_usize, 1_usize)])?;
    assert_eq!(topology.bfs(NodeId(0), None)?, [NodeId(0), NodeId(1)]);
    Ok(())
}
