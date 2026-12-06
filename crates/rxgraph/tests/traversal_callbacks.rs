use std::result::Result;

use rxgraph::{
    Graph, GraphError, GraphId, OwnedGraphId, SearchOptions, Transition, TraversalStrategy,
};

#[test]
fn traversal_observers_follow_global_bfs_and_dfs_order() -> Result<(), GraphError> {
    let graph = Graph::from_topology(
        ["a", "b", "c", "d"],
        [
            ("ab", "a", "b"),
            ("ac", "a", "c"),
            ("bc", "b", "c"),
            ("bd", "b", "d"),
            ("da", "d", "a"),
        ],
    )?;
    let mut edges = Vec::new();
    let nodes = graph.bfs_with("a", None, |step| {
        edges.push((
            OwnedGraphId::from(step.src_id().unwrap()),
            OwnedGraphId::from(step.edge_id().unwrap()),
            OwnedGraphId::from(step.dest_id().unwrap()),
            step.depth(),
        ))
    })?;
    assert_eq!(nodes, graph.bfs("a", None)?);
    assert_eq!(
        edges,
        [
            (
                OwnedGraphId::from("a"),
                OwnedGraphId::from("ab"),
                OwnedGraphId::from("b"),
                1
            ),
            (
                OwnedGraphId::from("a"),
                OwnedGraphId::from("ac"),
                OwnedGraphId::from("c"),
                1
            ),
            (
                OwnedGraphId::from("b"),
                OwnedGraphId::from("bd"),
                OwnedGraphId::from("d"),
                2
            )
        ]
    );
    edges.clear();
    let nodes = graph.dfs_with("a", Some(2), |step| {
        edges.push((
            OwnedGraphId::from(step.src_id().unwrap()),
            OwnedGraphId::from(step.edge_id().unwrap()),
            OwnedGraphId::from(step.dest_id().unwrap()),
            step.depth(),
        ))
    })?;
    assert_eq!(nodes, graph.dfs("a", Some(2))?);
    assert_eq!(
        edges,
        [
            (
                OwnedGraphId::from("a"),
                OwnedGraphId::from("ab"),
                OwnedGraphId::from("b"),
                1
            ),
            (
                OwnedGraphId::from("b"),
                OwnedGraphId::from("bc"),
                OwnedGraphId::from("c"),
                2
            ),
            (
                OwnedGraphId::from("b"),
                OwnedGraphId::from("bd"),
                OwnedGraphId::from("d"),
                2
            )
        ]
    );
    assert!(graph.bfs_with("unknown", None, |_| {}).is_err());
    Ok(())
}

#[test]
fn transition_closure_can_filter_payloads_and_carry_path_state()
-> Result<(), Box<dyn std::error::Error>> {
    let graph = Graph::from_parts(
        [
            ("start", true),
            ("closed", false),
            ("middle", true),
            ("goal", true),
        ],
        [
            ("blocked", "start", "closed", 1_u32),
            ("first", "start", "middle", 5),
            ("second", "middle", "goal", 7),
            ("expensive", "start", "goal", 20),
        ],
    )?;
    let mut observed = Vec::new();
    graph.bfs_with("start", None, |cx| {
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
                assert_eq!(
                    cx.depth(),
                    if cx.src_external_id()? == Some(GraphId::Str("middle")) {
                        2
                    } else {
                        1
                    }
                );
                let total = cx.state() + cx.edge()?;
                if !*cx.dest()? || total > 15 {
                    return Ok(Transition::Reject);
                }
                Ok(if cx.dest_external_id()? == Some(GraphId::Str("goal")) {
                    Transition::Complete(total)
                } else {
                    Transition::Continue(total)
                })
            },
            SearchOptions {
                strategy,
                ..SearchOptions::new(["start"])
            },
        )?;
        assert_eq!(result.paths.len(), 1);
        assert_eq!(result.paths[0].state, 12);
        assert_eq!(
            result.paths[0]
                .nodes
                .iter()
                .map(|node| node.external_id.unwrap())
                .collect::<Vec<_>>(),
            [
                GraphId::Str("start"),
                GraphId::Str("middle"),
                GraphId::Str("goal")
            ]
        );
    }
    Ok(())
}

#[test]
fn transition_closure_preserves_custom_errors() -> Result<(), Box<dyn std::error::Error>> {
    let graph = Graph::from_parts([(1_u64, ()), (2, ())], [(1, 1, 2, ())])?;
    let error = graph
        .search_with(
            (),
            |_| -> Result<Transition<()>, std::io::Error> {
                Err(std::io::Error::other("rejected"))
            },
            SearchOptions::new([1_u64]),
        )
        .unwrap_err();
    assert!(
        matches!(error, rxgraph::SearchError::Kernel(error) if error.to_string() == "rejected")
    );
    Ok(())
}

#[test]
fn transition_closure_works_with_topology_graphs() -> Result<(), GraphError> {
    let graph = Graph::from_topology(["a", "b", "c"], [("ab", "a", "b"), ("bc", "b", "c")])?;
    let result = graph.search_with(
        0_u32,
        |cx| {
            let next = cx.state() + 1;
            assert_eq!(cx.depth(), next as usize);
            Ok(if cx.dest_id() == Some(GraphId::Str("c")) {
                Transition::Complete(next)
            } else {
                Transition::Yield(next)
            })
        },
        SearchOptions::new(["a"]),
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
