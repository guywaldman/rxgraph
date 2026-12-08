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


def test_from_edges_preserves_generator_snapshot_and_independent_empty_attrs():
    payload = {"cost": 1}

    def edges():
        yield (0, 1, payload)
        payload["cost"] = 2
        yield (1, 2, payload)

    graph = rxg.Graph.from_edges(edges())
    payload["cost"] = 9
    assert [edge.payload for edge in graph.edges()] == [{"cost": 2}, {"cost": 2}]
    graph.update_node(0, name="first")
    assert [node.payload["name"] for node in graph.nodes()] == ["first", None, None]
    graph.update_node(2, name="last")
    assert [node.payload["name"] for node in graph.nodes()] == ["first", None, "last"]


@pytest.mark.parametrize("graph_type", [rxg.Graph, rxg.BidirectionalGraph])
def test_from_edges_mixed_payloads_and_later_mutation(graph_type):
    graph = graph_type.from_edges(
        iter([(0, 1), (1, 2, {"cost": 7}), (2, 2, {})]),
        nodes=iter([{}, {"name": "middle"}, {}]),
    )
    assert graph.node_count == 3
    assert graph.shortest_path(0, 2) == [0, 1, 2]
    assert [node.payload["name"] for node in graph.nodes()] == [None, "middle", None]
    assert sum(edge.payload["cost"] == 7 for edge in graph.edges()) == (
        2 if graph_type is rxg.BidirectionalGraph else 1
    )
    graph.add_edge(0, 2, cost=3)
    assert graph.shortest_path(0, 2) == [0, 2]
    graph.remove_edge(0)
    assert graph.shortest_path(0, 2) == [0, 2]


def test_shortest_path_uses_direct_edges_before_two_hops():
    graph = rxg.Graph.from_edges(
        [(0, 0), (0, 1), (0, 1), (0, 2), (1, 3), (2, 3), (0, 3)]
    )
    assert graph.shortest_path(0, 3) == [0, 3]
    graph.remove_edge(6)
    assert graph.shortest_path(0, 3) == [0, 1, 3]
    assert graph.shortest_path(3, 0) is None


def test_from_edges_honors_subclass_bulk_overrides():
    class CustomGraph(rxg.Graph):
        def __init__(self):
            super().__init__()
            self.calls = []

        def add_nodes_from(self, nodes):
            self.calls.append("nodes")
            super().add_nodes_from(nodes)

        def add_edges_from(self, edges):
            self.calls.append("edges")
            super().add_edges_from(edges)

    graph = CustomGraph.from_edges([(0, 1), (1, 2)])
    assert graph.calls == ["nodes", "edges"]
    assert graph.shortest_path(0, 2) == [0, 1, 2]


def test_shortest_path_honors_subclass_node_validation():
    class CustomGraph(rxg.Graph):
        def _node_id(self, node):
            if node == 0:
                raise ValueError("custom node validation")
            return super()._node_id(node)

    graph = CustomGraph.from_edges([(0, 1)])
    with pytest.raises(ValueError, match="custom node validation"):
        graph.shortest_path(0, 1)


def test_from_edges_falls_back_for_custom_inputs():
    class CustomInt(int):
        pass

    class CustomAttrs(dict):
        pass

    graph = rxg.Graph.from_edges([(0, 1), (CustomInt(1), 2, CustomAttrs(cost=7))])
    assert graph.shortest_path(0, 2) == [0, 1, 2]
    assert list(graph.edges())[1].payload["cost"] == 7
    with pytest.raises(ValueError, match="graph-local IDs"):
        rxg.Graph.from_edges([(0, True)])


def test_from_edges_fast_path_copies_sparse_payloads():
    attrs = {"cost": 7}
    graph = rxg.Graph.from_edges([(0, 1), (1, 2, attrs), (2, 3)])
    attrs["cost"] = 9
    assert [edge.payload["cost"] for edge in graph.edges()] == [None, 7, None]
    graph.add_edge(3, 0, cost=4)
    assert graph.shortest_path(3, 2) == [3, 0, 1, 2]
