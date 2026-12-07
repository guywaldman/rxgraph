use std::result::Result;

use rxgraph::{Graph, GraphError, GraphId, SearchOptions, Transition, TraversalStrategy};

#[test]
fn traversal_observers_follow_global_bfs_and_dfs_order() -> Result<(), GraphError> {
    let graph = Graph::from_parts(
        [(), (), (), ()],
        [(0_usize, 1_usize), (0, 2), (1, 2), (1, 3), (3, 0)],
    )?;
    let mut edges = Vec::new();
    let nodes = graph.bfs_with(GraphId(0), None, |step| {
        edges.push((step.src_id(), step.edge_id(), step.dest_id(), step.depth()))
    })?;
    assert_eq!(nodes, graph.bfs(GraphId(0), None)?);
    assert_eq!(
        edges,
        [
            (GraphId(0), GraphId(0), GraphId(1), 1),
            (GraphId(0), GraphId(1), GraphId(2), 1),
            (GraphId(1), GraphId(3), GraphId(3), 2)
        ]
    );
    edges.clear();
    let nodes = graph.dfs_with(GraphId(0), Some(2), |step| {
        edges.push((step.src_id(), step.edge_id(), step.dest_id(), step.depth()))
    })?;
    assert_eq!(nodes, graph.dfs(GraphId(0), Some(2))?);
    assert_eq!(
        edges,
        [
            (GraphId(0), GraphId(0), GraphId(1), 1),
            (GraphId(1), GraphId(2), GraphId(2), 2),
            (GraphId(1), GraphId(3), GraphId(3), 2)
        ]
    );
    assert!(graph.bfs_with(GraphId(99), None, |_| {}).is_err());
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
    graph.bfs_with(GraphId(0), None, |cx| {
        observed.push((*cx.dest().unwrap(), *cx.edge().unwrap(), cx.depth()));
    })?;
    assert_eq!(observed, [(false, 1, 1), (true, 5, 1), (true, 20, 1)]);
    for strategy in [
        TraversalStrategy::BreadthFirst,
        TraversalStrategy::DepthFirst,
    ] {
        let result = graph.search_with(
            0_u32,
            |cx| -> Result<Transition<u32>, GraphError> {
                assert_eq!(cx.depth(), if cx.src_id() == GraphId(2) { 2 } else { 1 });
                let total = cx.state() + cx.edge()?;
                if !*cx.dest()? || total > 15 {
                    return Ok(Transition::Reject);
                }
                Ok(if cx.dest_id() == GraphId(3) {
                    Transition::Complete(total)
                } else {
                    Transition::Continue(total)
                })
            },
            SearchOptions {
                strategy,
                ..SearchOptions::new([GraphId(0)])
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
            [GraphId(0), GraphId(2), GraphId(3)]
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
            SearchOptions::new([GraphId(0)]),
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
            Ok(if cx.dest_id() == GraphId(2) {
                Transition::Complete(next)
            } else {
                Transition::Yield(next)
            })
        },
        SearchOptions::new([GraphId(0)]),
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
