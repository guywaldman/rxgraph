use std::result::Result;

use rxgraph::{Graph, GraphError, NodeId, SearchOptions, Transition, TraversalStrategy};

#[test]
fn traversal_observers_follow_global_bfs_and_dfs_order() -> Result<(), GraphError> {
    let graph = Graph::from_parts(
        [(), (), (), ()],
        [(0_usize, 1_usize), (0, 2), (1, 2), (1, 3), (3, 0)],
    )?;
    let mut edges = Vec::new();
    let nodes = graph.bfs_with(NodeId(0), None, |step| {
        edges.push((step.src_id(), step.edge_id(), step.dest_id(), step.depth()));
        false
    })?;
    assert_eq!(nodes, graph.bfs(NodeId(0), None)?);
    assert_eq!(
        edges,
        [
            (NodeId(0), NodeId(0), NodeId(1), 1),
            (NodeId(0), NodeId(1), NodeId(2), 1),
            (NodeId(1), NodeId(3), NodeId(3), 2)
        ]
    );
    edges.clear();
    let nodes = graph.dfs_with(NodeId(0), Some(2), |step| {
        edges.push((step.src_id(), step.edge_id(), step.dest_id(), step.depth()));
        false
    })?;
    assert_eq!(nodes, graph.dfs(NodeId(0), Some(2))?);
    assert_eq!(
        edges,
        [
            (NodeId(0), NodeId(0), NodeId(1), 1),
            (NodeId(1), NodeId(2), NodeId(2), 2),
            (NodeId(1), NodeId(3), NodeId(3), 2)
        ]
    );
    assert!(graph.bfs_with(NodeId(99), None, |_| false).is_err());
    Ok(())
}

#[test]
fn transition_closure_can_filter_payloads_and_carry_path_state()
-> Result<(), Box<dyn std::error::Error>> {
    let graph = Graph::from_parts(
        [true, false, true, true],
        [(0_usize, 1_usize, 1_u32), (0, 2, 5), (2, 3, 7), (0, 3, 20)],
    )?;
    let mut observed = Vec::new();
    graph.bfs_with(NodeId(0), None, |cx| {
        observed.push((*cx.dest().unwrap(), *cx.edge().unwrap(), cx.depth()));
        false
    })?;
    assert_eq!(observed, [(false, 1, 1), (true, 5, 1), (true, 20, 1)]);
    for strategy in [
        TraversalStrategy::BreadthFirst,
        TraversalStrategy::DepthFirst,
    ] {
        let result = graph.search_with(
            0_u32,
            |cx| -> Result<Transition<u32>, GraphError> {
                assert_eq!(cx.depth(), if cx.src_id() == NodeId(2) { 2 } else { 1 });
                let total = cx.state() + cx.edge()?;
                if !*cx.dest()? || total > 15 {
                    return Ok(Transition::Reject);
                }
                Ok(if cx.dest_id() == NodeId(3) {
                    Transition::Complete(total)
                } else {
                    Transition::Continue(total)
                })
            },
            SearchOptions {
                strategy,
                ..SearchOptions::new([NodeId(0)])
            },
        )?;
        assert_eq!(result.paths.len(), 1);
        assert_eq!(result.paths[0].state, 12);
        assert_eq!(
            result.paths[0]
                .nodes
                .iter()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            [NodeId(0), NodeId(2), NodeId(3)]
        );
    }
    Ok(())
}

#[test]
fn transition_closure_preserves_custom_errors() -> Result<(), Box<dyn std::error::Error>> {
    let graph = Graph::from_parts([(), ()], [(0_usize, 1_usize, ())])?;
    let error = graph
        .search_with(
            (),
            |_| -> Result<Transition<()>, std::io::Error> {
                Err(std::io::Error::other("rejected"))
            },
            SearchOptions::new([NodeId(0)]),
        )
        .unwrap_err();
    assert!(
        matches!(error, rxgraph::SearchError::Kernel(error) if error.to_string() == "rejected")
    );
    Ok(())
}

#[test]
fn transition_closure_works_with_topology_graphs() -> Result<(), GraphError> {
    let graph = Graph::from_parts([(), (), ()], [(0_usize, 1_usize), (1, 2)])?;
    let result = graph.search_with(
        0_u32,
        |cx| {
            let next = cx.state() + 1;
            assert_eq!(cx.depth(), next as usize);
            Ok(if cx.dest_id() == NodeId(2) {
                Transition::Complete(next)
            } else {
                Transition::Yield(next)
            })
        },
        SearchOptions::new([NodeId(0)]),
    )?;
    assert_eq!(
        result
            .paths
            .iter()
            .map(|path| path.state)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    Ok(())
}

#[test]
fn transition_closure_works_with_implicit_graphs() -> Result<(), Box<dyn std::error::Error>> {
    let graph = rxgraph::ImplicitGraph::new(|&node: &u64| {
        Ok(if node < 2 { vec![node + 1] } else { Vec::new() })
    });
    let result = graph.search_with(
        [0],
        0_u32,
        |cx| -> Result<_, GraphError> {
            let next = cx.state() + 1;
            assert_eq!(cx.depth(), next as usize);
            Ok(if *cx.dest()? == 2 {
                Transition::Complete(next)
            } else {
                Transition::Continue(next)
            })
        },
        SearchOptions::default(),
    )?;
    assert_eq!(result.paths.len(), 1);
    assert_eq!(result.paths[0].state, 2);
    Ok(())
}

#[test]
fn callback_stops_bfs_and_dfs_after_including_the_matching_node() -> Result<(), GraphError> {
    let edges = [
        (0_usize, 1_usize),
        (0, 2),
        (1, 3),
        (1, 4),
        (3, 5),
        (2, 6),
        (3, 0),
    ];
    let topology = Graph::from_parts([(); 7], edges)?;
    let typed = Graph::from_parts([0_u8, 1, 2, 3, 4, 5, 6], edges.map(|(a, b)| (a, b, ())))?;

    macro_rules! check {
        ($graph:expr) => {{
            let mut calls = Vec::new();
            let bfs = $graph.bfs_with(NodeId(0), None, |step| {
                calls.push(step.dest_id());
                step.dest_id() == NodeId(3)
            })?;
            assert_eq!(bfs, [NodeId(0), NodeId(1), NodeId(2), NodeId(3)]);
            assert_eq!(calls, [NodeId(1), NodeId(2), NodeId(3)]);

            calls.clear();
            let dfs = $graph.dfs_with(NodeId(0), None, |step| {
                calls.push(step.dest_id());
                step.dest_id() == NodeId(3)
            })?;
            assert_eq!(dfs, [NodeId(0), NodeId(1), NodeId(3)]);
            assert_eq!(calls, [NodeId(1), NodeId(3)]);

            assert_eq!(
                $graph.bfs_with(NodeId(0), None, |_| false)?,
                $graph.bfs(NodeId(0), None)?
            );
            assert_eq!(
                $graph.dfs_with(NodeId(0), None, |_| false)?,
                $graph.dfs(NodeId(0), None)?
            );
            assert_eq!(
                $graph.bfs_with(NodeId(0), Some(0), |_| panic!("start has no callback"))?,
                [NodeId(0)]
            );
            assert_eq!(
                $graph.dfs_with(NodeId(0), Some(0), |_| panic!("start has no callback"))?,
                [NodeId(0)]
            );
        }};
    }
    check!(topology);
    check!(typed);
    assert_eq!(
        typed.bfs_with(NodeId(0), None, |step| *step.dest().unwrap() == 1)?,
        [NodeId(0), NodeId(1)]
    );
    Ok(())
}

#[test]
fn find_visits_start_and_stops_in_traversal_order() -> Result<(), GraphError> {
    let graph = Graph::from_parts(
        [0_u8, 1, 2, 3, 4],
        [
            (0_usize, 1_usize, ()),
            (0, 2, ()),
            (1, 3, ()),
            (3, 4, ()),
            (4, 0, ()),
        ],
    )?;
    let mut visited = Vec::new();
    assert_eq!(
        graph.bfs_find(0_usize, None, |node| {
            visited.push(*node);
            *node == 2 || *node == 3
        })?,
        Some(NodeId(2))
    );
    assert_eq!(visited, [0, 1, 2]);
    visited.clear();
    assert_eq!(
        graph.dfs_find(0_usize, None, |node| {
            visited.push(*node);
            *node == 2 || *node == 3
        })?,
        Some(NodeId(3))
    );
    assert_eq!(visited, [0, 1, 3]);
    assert_eq!(
        graph.bfs_find(0_usize, Some(0), |node| *node == 0)?,
        Some(NodeId(0))
    );
    assert_eq!(graph.dfs_find(0_usize, Some(1), |node| *node == 4)?, None);
    assert_eq!(graph.bfs_find(0_usize, None, |node| *node == 99)?, None);
    assert!(
        graph
            .dfs_find(99_usize, None, |_| panic!("invalid start"))
            .is_err()
    );
    Ok(())
}

#[test]
fn find_works_on_columnar_graphs() -> Result<(), GraphError> {
    use arrow::array::record_batch;
    let nodes = record_batch![
        ("id", UInt64, vec![0, 1, 2]),
        ("value", UInt64, vec![10, 20, 30])
    ]
    .unwrap();
    let edges = record_batch![
        ("id", UInt64, vec![0, 1]),
        ("src", UInt64, vec![0, 1]),
        ("dest", UInt64, vec![1, 2])
    ]
    .unwrap();
    let graph = rxgraph::ColumnarGraph::from_arrow(nodes, edges)?;
    assert_eq!(
        graph.bfs_find(0_usize, None, |row| row.u64("value").unwrap() == Some(30))?,
        Some(NodeId(2))
    );
    assert_eq!(
        graph.dfs_find(0_usize, Some(1), |row| row.u64("value").unwrap()
            == Some(30))?,
        None
    );
    Ok(())
}

#[test]
fn find_propagates_store_errors() -> Result<(), GraphError> {
    struct Store;
    impl rxgraph::native::GraphStore for Store {
        type Node = ();
        type Edge = ();
        fn node(&self, id: NodeId) -> Result<&(), GraphError> {
            if id == NodeId(1) {
                Err(GraphError::new(std::io::Error::other("node failed")))
            } else {
                Ok(&())
            }
        }
        fn edge(&self, _: rxgraph::EdgeId) -> Result<&(), GraphError> {
            Ok(&())
        }
    }
    let topology = rxgraph::ColumnarGraph::from_parts([(), ()], [(0_usize, 1_usize)])?;
    let graph = topology.with_store(Store)?;
    for result in [
        graph.bfs_find(0_usize, None, |_| false),
        graph.dfs_find(0_usize, None, |_| false),
    ] {
        assert!(result.unwrap_err().to_string().contains("node failed"));
    }
    Ok(())
}
