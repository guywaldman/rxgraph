use rxgraph::{EdgeId, Graph, NodeId};

#[test]
fn ids_are_interchangeable_and_unsigned_conversions_are_checked() {
    let node: NodeId = 7_u8.into();
    let edge: EdgeId = node;
    assert_eq!(edge, EdgeId(7));
    assert_eq!(NodeId::from(8_u16), NodeId(8));
    #[cfg(any(target_pointer_width = "32", target_pointer_width = "64"))]
    assert_eq!(EdgeId::from(9_u32), EdgeId(9));
    #[cfg(target_pointer_width = "16")]
    assert_eq!(EdgeId::try_from(9_u32).unwrap(), EdgeId(9));
    #[cfg(target_pointer_width = "64")]
    assert_eq!(EdgeId::from(9_u64), EdgeId(9));
    assert_eq!(NodeId::from(10_usize), NodeId(10));
    assert_eq!(usize::from(edge), 7);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(NodeId::from(11_u64), NodeId(11));
    #[cfg(not(target_pointer_width = "64"))]
    assert_eq!(NodeId::try_from(11_u64).unwrap(), NodeId(11));
    assert_eq!(EdgeId::try_from(12_u128).unwrap(), EdgeId(12));
    assert!(NodeId::try_from(usize::MAX as u128 + 1).is_err());
    #[cfg(target_pointer_width = "64")]
    assert_eq!(usize::from(EdgeId::from(u64::MAX)), usize::MAX);
    #[cfg(not(target_pointer_width = "64"))]
    assert!(EdgeId::try_from(u64::MAX).is_err());
}

#[test]
fn node_and_edge_apis_accept_both_names() -> Result<(), rxgraph::GraphError> {
    let mut graph = Graph::<&str, ()>::new()?;
    let start: NodeId = graph.add_node("start");
    let end = graph.add_node("end");
    let edge: EdgeId = graph.add_edge(start, end, ())?;
    assert_eq!(graph.node_at(0_u8)?, &"start");
    assert_eq!(graph.node_at(1_u16)?, &"end");
    assert_eq!(graph.edge_at(edge)?, &());
    assert_eq!(graph.edge_at(NodeId(0))?, &());
    Ok(())
}
