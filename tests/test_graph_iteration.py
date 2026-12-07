import polars as pl
import pytest

import rxgraph as rx


def test_empty_and_payload_free_iterators():
    graph = rx.Graph()
    assert list(graph.nodes()) == []
    assert list(graph.edges()) == []
    graph.add_edge("a", "b")
    assert list(graph.nodes()) == [rx.Node("a", {}), rx.Node("b", {})]
    assert list(graph.edges()) == [rx.Edge(0, "a", "b", {})]


def test_mutation_ids_and_snapshot_iterators():
    graph = rx.Graph()
    assert graph.add_node("named", label="old") == "named"
    first = graph.add_node(label="generated")
    second = graph.add_node(label="second")
    assert (first, second) == (0, 1)
    assert graph.add_node("named", label="new") == "named"
    edge = graph.add_edge("named", first, weight=1)
    other = graph.add_edge(first, second, weight=2)
    nodes = graph.nodes()
    edges = graph.edges()
    graph.remove_edge("named", first)
    third = graph.add_edge("named", second, weight=3)
    assert (edge, other, third) == (0, 1, 2)
    assert {node.id: node.payload for node in nodes} == {
        "named": {"label": "new"},
        0: {"label": "generated"},
        1: {"label": "second"},
    }
    assert [(e.id, e.source, e.destination, e.payload) for e in edges] == [
        (0, "named", 0, {"weight": 1}),
        (1, 0, 1, {"weight": 2}),
    ]
    assert {edge.id for edge in graph.edges()} == {1, 2}


def test_bidirectional_edges_retain_logical_ids():
    graph = rx.BidirectionalGraph()
    edge = graph.add_edge("a", "b", weight=5)
    assert list(graph.edges()) == [
        rx.Edge(edge, "a", "b", {"weight": 5}),
        rx.Edge(edge, "b", "a", {"weight": 5}),
    ]
    graph.remove_edge("a", "b")
    next_edge = graph.add_edge("a", "b", weight=7)
    assert next_edge != edge
    assert {edge.id for edge in graph.edges()} == {next_edge}


@pytest.mark.parametrize("mode", ["eager", "lazy", "parquet_eager", "parquet_lazy"])
def test_table_graphs_and_lazy_payloads(tmp_path, mode):
    nodes = pl.DataFrame(
        {"id": ["a", "b", "isolated"], "info": [{"name": "A"}, {"name": "B"}, None]}
    )
    edges = pl.DataFrame({"id": ["e"], "src": ["a"], "dest": ["b"], "cost": [3]})
    if mode == "eager":
        graph = rx.Graph(nodes, edges)
    elif mode == "lazy":
        graph = rx.Graph.from_lazy(nodes.lazy(), edges.lazy())
    else:
        node_path = tmp_path / "nodes.parquet"
        edge_path = tmp_path / "edges.parquet"
        nodes.write_parquet(node_path)
        edges.write_parquet(edge_path)
        graph = rx.Graph.from_parquet(
            node_path, edge_path, payloads=mode.removeprefix("parquet_")
        )
    assert list(graph.nodes()) == [
        rx.Node("a", {"info": {"name": "A"}}),
        rx.Node("b", {"info": {"name": "B"}}),
        rx.Node("isolated", {"info": None}),
    ]
    assert list(graph.edges()) == [rx.Edge("e", "a", "b", {"cost": 3})]


def test_lazy_parquet_uses_the_same_endpoint_columns_as_the_graph(tmp_path):
    nodes = pl.DataFrame({"id": ["a", "b"]})
    edges = pl.DataFrame(
        {
            "id": ["e"],
            "src_id": ["a"],
            "dest_id": ["b"],
            "src": ["b"],
            "dest": ["a"],
            "cost": [3],
        }
    )
    node_path, edge_path = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    graph = rx.Graph.from_parquet(node_path, edge_path, payloads="lazy")
    assert list(graph.edges()) == [rx.Edge("e", "a", "b", {"cost": 3})]


def test_node_and_edge_debug_and_print():
    graph = rx.Graph.from_edges([("a", "b", {"cost": 3})])
    node = next(graph.nodes())
    edge = next(graph.edges())
    assert repr(node) == "Node(id='a', payload={})"
    assert str(node) == repr(node)
    assert repr(edge) == "Edge(id=0, source='a', destination='b', payload={'cost': 3})"
    assert str(edge) == repr(edge)
