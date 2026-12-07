from dataclasses import asdict, is_dataclass
import pytest
import rxgraph as rxg


def test_from_edges_algorithms_return_ids():
    graph = rxg.Graph.from_edges(
        [(0, 1), (0, 2), (1, 3), (2, 3)], nodes=[{} for _ in range(5)]
    )
    assert (graph.node_count, graph.edge_count) == (5, 4)
    assert graph.bfs(0) == [0, 1, 2, 3]
    assert graph.dfs(0) == [0, 1, 3, 2]
    assert graph.shortest_path(0, 3) == [0, 1, 3]
    assert graph.shortest_path(3, 0) is None
    assert graph.bfs(4) == [4]
    assert graph.weakly_connected_components() == [[0, 1, 2, 3], [4]]


def test_digraph_from_edges_traverses_both_directions():
    graph = rxg.BidirectionalGraph.from_edges(
        [(0, 1), (1, 2)], nodes=[{} for _ in range(4)]
    )
    assert (graph.node_count, graph.edge_count) == (4, 4)
    assert graph.shortest_path(2, 0) == [2, 1, 0]
    assert graph.shortest_path(0, 2) == [0, 1, 2]
    assert graph.bfs(3) == [3]


def test_from_edges_infers_nodes_through_largest_endpoint():
    graph = rxg.Graph.from_edges([(0, 2), (2, 3)])
    assert graph.node_count == 4
    assert graph.shortest_path(0, 3) == [0, 2, 3]
    assert graph.bfs(1) == [1]


def test_from_edges_traversal_returns_ids():
    graph = rxg.Graph.from_edges(
        [(0, 1, {"price": 5}), (1, 2, {"price": 6}), (0, 2, {"price": 100})],
        nodes=[{"closed": False} for _ in range(3)],
    )
    result = graph.search(
        start_nodes=[0],
        kernel="weighted_budget",
        params={"weight_col": "price", "budget": 19, "target": 2},
        max_depth=3,
        max_paths=10,
    )
    assert len(result.paths) == 1
    assert is_dataclass(result) and is_dataclass(result.paths[0])
    assert asdict(result.paths[0]) == {
        "nodes": [0, 1, 2],
        "edges": [0, 1],
        "state": {"spent": 11},
        "intermediate_states": None,
    }


def test_from_edges_rejects_invalid_ids_and_reserved_attrs():
    graph = rxg.Graph.from_edges([(0, 1)])
    with pytest.raises(ValueError, match="node id 99"):
        graph.bfs(99)
    with pytest.raises(ValueError, match="reserved keys: id"):
        rxg.Graph.from_edges([], nodes=[{"id": 1}])
    with pytest.raises(ValueError, match="reserved keys: src"):
        rxg.Graph.from_edges([(0, 1, {"src": 1})])
    with pytest.raises(ValueError, match="reserved keys: id"):
        rxg.Graph.from_edges([(0, 1, {"id": 1})])
    with pytest.raises(ValueError):
        rxg.Graph.from_edges([("a", "b")])


def test_degrees_use_ids_and_follow_mutations():
    graph = rxg.Graph.from_edges([(0, 1), (1, 1)], nodes=[{}, {}, {}])
    assert graph.out_degrees() == {0: 1, 1: 1, 2: 0}
    assert graph.in_degrees() == {0: 0, 1: 2, 2: 0}
    assert graph.degrees() == {0: 1, 1: 3, 2: 0}
    graph.remove_node(1)
    assert graph.degrees() == {0: 0, 1: 0}
