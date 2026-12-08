import polars as pl
import pytest
import rxgraph as rx


def test_empty_and_payload_free_iterators():
    graph = rx.Graph()
    assert list(graph.nodes()) == []
    assert list(graph.edges()) == []
    graph.add_node()
    graph.add_node()
    graph.add_edge(0, 1)
    assert list(graph.nodes()) == [rx.Node(0, {}), rx.Node(1, {})]
    assert list(graph.edges()) == [rx.Edge(0, 0, 1, {})]


def test_mutation_ids_and_snapshot_iterators():
    graph = rx.Graph()
    assert graph.add_node(label="old") == 0
    first = graph.add_node(label="generated")
    second = graph.add_node(label="second")
    assert (first, second) == (1, 2)
    edge = graph.add_edge(0, first, weight=1)
    other = graph.add_edge(first, second, weight=2)
    nodes = graph.nodes()
    edges = graph.edges()
    graph.remove_edge(edge)
    third = graph.add_edge(0, second, weight=3)
    assert (edge, other, third) == (0, 1, 1)
    assert {node.id: node.payload for node in nodes} == {
        0: {"label": "old"},
        1: {"label": "generated"},
        2: {"label": "second"},
    }
    assert [(e.id, e.source, e.destination, e.payload) for e in edges] == [
        (0, 0, 1, {"weight": 1}),
        (1, 1, 2, {"weight": 2}),
    ]
    assert {edge.id for edge in graph.edges()} == {0, 1}


def test_bidirectional_edges_have_distinct_local_ids():
    graph = rx.BidirectionalGraph()
    graph.add_node()
    graph.add_node()
    edge = graph.add_edge(0, 1, weight=5)
    assert list(graph.edges()) == [
        rx.Edge(0, 0, 1, {"weight": 5}),
        rx.Edge(1, 1, 0, {"weight": 5}),
    ]
    graph.remove_edge(edge)
    assert graph.edge_count == 0
    assert graph.add_edge(0, 1, weight=7) == 0
    assert {edge.id for edge in graph.edges()} == {0, 1}


@pytest.mark.parametrize("mode", ["eager", "lazy", "parquet_eager", "parquet_lazy"])
def test_table_graphs_and_lazy_payloads(tmp_path, mode):
    nodes = pl.DataFrame(
        {
            "id": pl.Series([0, 1, 2], dtype=pl.UInt64),
            "info": [{"name": "A"}, {"name": "B"}, None],
        }
    )
    edges = pl.DataFrame(
        {
            "id": pl.Series([0], dtype=pl.UInt64),
            "src": pl.Series([0], dtype=pl.UInt64),
            "dest": pl.Series([1], dtype=pl.UInt64),
            "cost": [3],
        }
    )
    if mode == "eager":
        graph = rx.Graph(nodes, edges)
    elif mode == "lazy":
        graph = rx.Graph.from_lazy(nodes.lazy(), edges.lazy())
    else:
        node_path, edge_path = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
        nodes.write_parquet(node_path)
        edges.write_parquet(edge_path)
        graph = rx.Graph.from_parquet(
            node_path, edge_path, payloads=mode.removeprefix("parquet_")
        )
    assert list(graph.nodes()) == [
        rx.Node(0, {"info": {"name": "A"}}),
        rx.Node(1, {"info": {"name": "B"}}),
        rx.Node(2, {"info": None}),
    ]
    assert list(graph.edges()) == [rx.Edge(0, 0, 1, {"cost": 3})]


def test_lazy_parquet_uses_the_same_endpoint_columns_as_the_graph(tmp_path):
    nodes = pl.DataFrame({"id": [0, 1]}, schema={"id": pl.UInt64})
    edges = pl.DataFrame(
        {
            "id": [0],
            "src_id": [0],
            "dest_id": [1],
            "src": [1],
            "dest": [0],
            "cost": [3],
        },
        schema={
            "id": pl.UInt64,
            "src_id": pl.UInt64,
            "dest_id": pl.UInt64,
            "src": pl.UInt64,
            "dest": pl.UInt64,
            "cost": pl.Int64,
        },
    )
    node_path, edge_path = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    graph = rx.Graph.from_parquet(node_path, edge_path, payloads="lazy")
    assert list(graph.edges()) == [rx.Edge(0, 0, 1, {"cost": 3})]


def test_node_and_edge_debug_and_print():
    graph = rx.Graph.from_edges([(0, 1, {"cost": 3})])
    node = next(graph.nodes())
    edge = next(graph.edges())
    assert repr(node) == "Node(id=0, payload={})"
    assert str(node) == repr(node)
    assert repr(edge) == "Edge(id=0, source=0, destination=1, payload={'cost': 3})"
    assert str(edge) == repr(edge)
