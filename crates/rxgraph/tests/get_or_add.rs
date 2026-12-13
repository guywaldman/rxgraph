use rxgraph::{EdgeId, Graph, GraphError, NodeId};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, PartialEq, Eq)]
struct Collision(u32);

impl Hash for Collision {
    fn hash<H: Hasher>(&self, state: &mut H) {
        0_u8.hash(state);
    }
}

#[test]
fn finds_equal_payloads_despite_hash_collisions_and_parallel_edges() -> Result<(), GraphError> {
    let mut graph = Graph::from_parts(
        [Collision(1), Collision(2), Collision(1)],
        [
            (0_usize, 1_usize, Collision(10)),
            (0, 1, Collision(20)),
            (0, 1, Collision(10)),
        ],
    )?;
    assert_eq!(graph.get_or_add_node(Collision(1)), NodeId(0));
    assert_eq!(graph.get_or_add_node(Collision(2)), NodeId(1));
    assert_eq!(graph.get_or_add_node(Collision(3)), NodeId(3));
    assert_eq!(graph.get_or_add_node(Collision(3)), NodeId(3));
    assert_eq!(
        graph.get_or_add_edge(0_usize, 1_usize, Collision(10))?,
        EdgeId(0)
    );
    assert_eq!(
        graph.get_or_add_edge(0_usize, 1_usize, Collision(20))?,
        EdgeId(1)
    );
    assert_eq!(
        graph.get_or_add_edge(1_usize, 0_usize, Collision(10))?,
        EdgeId(3)
    );
    assert_eq!(
        graph.get_or_add_edge(1_usize, 0_usize, Collision(10))?,
        EdgeId(3)
    );
    assert_eq!(
        graph.get_or_add_edge(0_usize, 1_usize, Collision(30))?,
        EdgeId(4)
    );
    assert!(
        graph
            .get_or_add_edge(99_usize, 0_usize, Collision(10))
            .is_err()
    );
    assert!(
        graph
            .get_or_add_edge(0_usize, 99_usize, Collision(10))
            .is_err()
    );
    assert_eq!((graph.node_count(), graph.edge_count()), (4, 5));
    // The regular append APIs continue allowing duplicates and parallel edges.
    assert_eq!(graph.add_node(Collision(1)), NodeId(4));
    assert_eq!(
        graph.add_edge(NodeId(0), NodeId(1), Collision(10))?,
        EdgeId(5)
    );
    assert_eq!(graph.get_or_add_node(Collision(1)), NodeId(0));
    assert_eq!(
        graph.get_or_add_edge(0_usize, 1_usize, Collision(10))?,
        EdgeId(0)
    );
    Ok(())
}

#[test]
fn indexes_follow_replacements_removals_extensions_and_id_shifts() -> Result<(), GraphError> {
    let mut graph = Graph::from_parts([10, 20, 30], [(0_usize, 1_usize, 1), (1, 2, 2), (2, 0, 3)])?;
    assert_eq!(graph.get_or_add_node(20), NodeId(1));
    assert_eq!(graph.get_or_add_edge(1_usize, 2_usize, 2)?, EdgeId(1));
    assert_eq!(graph.replace_node(NodeId(1), 40), Some(20));
    assert_eq!(graph.get_or_add_node(40), NodeId(1));
    assert_eq!(graph.get_or_add_node(20), NodeId(3));
    assert_eq!(
        graph.replace_edge(EdgeId(1), NodeId(1), NodeId(0), 4)?,
        Some(2)
    );
    assert_eq!(graph.get_or_add_edge(1_usize, 0_usize, 4)?, EdgeId(1));
    assert_eq!(graph.get_or_add_edge(1_usize, 2_usize, 2)?, EdgeId(3));
    assert_eq!(graph.remove_edge(EdgeId(0)), Some(1));
    assert_eq!(graph.get_or_add_edge(1_usize, 0_usize, 4)?, EdgeId(0));
    assert_eq!(graph.remove_node(NodeId(0)), Some(10));
    assert_eq!(graph.get_or_add_node(40), NodeId(0));
    assert_eq!(graph.get_or_add_edge(0_usize, 1_usize, 2)?, EdgeId(0));
    graph.extend([50], [(NodeId(0), NodeId(3), 5)])?;
    assert_eq!(graph.get_or_add_node(50), NodeId(3));
    assert_eq!(graph.get_or_add_edge(0_usize, 3_usize, 5)?, EdgeId(1));
    assert!(graph.extend([], [(NodeId(0), NodeId(99), 9)]).is_err());
    assert_eq!(graph.get_or_add_node(50), NodeId(3));
    assert_eq!(graph.get_or_add_edge(0_usize, 3_usize, 5)?, EdgeId(1));
    Ok(())
}

#[test]
fn interleaved_node_and_edge_indexes_survive_mutations_and_collisions() -> Result<(), GraphError> {
    let mut graph = Graph::<Collision, Collision>::new();
    let a = graph.get_or_add_node(Collision(1));
    let b = graph.get_or_add_node(Collision(2));
    assert_eq!(graph.get_or_add_edge(a, b, Collision(5))?, EdgeId(0));
    let c = graph.get_or_add_node(Collision(3));
    assert_eq!(graph.get_or_add_edge(a, b, Collision(5))?, EdgeId(0));
    assert_eq!(graph.get_or_add_edge(c, a, Collision(6))?, EdgeId(1));
    assert_eq!(graph.get_or_add_node(Collision(2)), b);

    let d = graph.add_node(Collision(4));
    assert_eq!(graph.get_or_add_node(Collision(3)), c);
    assert_eq!(graph.add_edge(d, c, Collision(7))?, EdgeId(2));
    assert_eq!(graph.get_or_add_edge(a, b, Collision(5))?, EdgeId(0));
    graph.extend([Collision(5)], [(d, a, Collision(8))])?;
    assert_eq!(graph.get_or_add_node(Collision(5)), NodeId(4));
    assert_eq!(graph.get_or_add_edge(d, a, Collision(8))?, EdgeId(3));

    assert_eq!(graph.replace_node(b, Collision(9)), Some(Collision(2)));
    assert_eq!(graph.get_or_add_node(Collision(9)), b);
    assert_eq!(graph.get_or_add_edge(a, b, Collision(5))?, EdgeId(0));
    assert_eq!(
        graph.replace_edge(EdgeId(1), d, b, Collision(10))?,
        Some(Collision(6))
    );
    assert_eq!(graph.get_or_add_edge(d, b, Collision(10))?, EdgeId(1));
    assert_eq!(graph.remove_edge(EdgeId(0)), Some(Collision(5)));
    assert_eq!(graph.get_or_add_edge(d, b, Collision(10))?, EdgeId(0));
    assert_eq!(graph.remove_node(a), Some(Collision(1)));
    assert_eq!(graph.get_or_add_node(Collision(9)), NodeId(0));
    assert_eq!(graph.get_or_add_node(Collision(3)), NodeId(1));
    assert_eq!(
        graph.get_or_add_edge(2_usize, 0_usize, Collision(10))?,
        EdgeId(0)
    );
    assert_eq!(
        graph.get_or_add_edge(2_usize, 1_usize, Collision(7))?,
        EdgeId(1)
    );

    for (src, dst) in [(99, 0), (0, 99)] {
        let expected = graph
            .add_edge(NodeId(src), NodeId(dst), Collision(11))
            .unwrap_err();
        let actual = graph.get_or_add_edge(src, dst, Collision(11)).unwrap_err();
        assert_eq!(actual.kind(), expected.kind());
        assert_eq!(actual.to_string(), expected.to_string());
    }
    assert_eq!(graph.get_or_add_node(Collision(9)), NodeId(0));
    assert_eq!(
        graph.get_or_add_edge(2_usize, 0_usize, Collision(10))?,
        EdgeId(0)
    );
    Ok(())
}

static HASH_CALLS: AtomicUsize = AtomicUsize::new(0);
#[derive(Debug, PartialEq, Eq)]
struct Counted(u32);
impl Hash for Counted {
    fn hash<H: Hasher>(&self, state: &mut H) {
        HASH_CALLS.fetch_add(1, Ordering::Relaxed);
        self.0.hash(state);
    }
}

#[test]
fn repeated_insertions_update_indexes_incrementally() -> Result<(), GraphError> {
    HASH_CALLS.store(0, Ordering::Relaxed);
    let mut graph = Graph::<Counted, Counted>::new();
    for id in 0..1000 {
        assert_eq!(graph.get_or_add_node(Counted(id)), NodeId(id as usize));
    }
    for id in 0..1000 {
        assert_eq!(
            graph.get_or_add_edge(0_usize, 1_usize, Counted(id))?,
            EdgeId(id as usize)
        );
    }
    assert!(HASH_CALLS.load(Ordering::Relaxed) < 5000);
    Ok(())
}
