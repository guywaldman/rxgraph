import polars as pl
import pytest
import rxgraph as rx


def test_mutation_uses_graph_local_ids_and_reindexes():
    graph = rx.Graph()
    assert [graph.add_node(name=name) for name in ("a", "b", "c")] == [0, 1, 2]
    assert graph.add_edge(0, 1, weight=3) == 0
    assert graph.add_edge(1, 2, weight=4) == 1
    assert graph.add_edge(0, 2, weight=5) == 2
    assert graph.bfs(0) == [0, 1, 2]
    graph.remove_node(1)
    assert [(node.id, node.payload["name"]) for node in graph.nodes()] == [
        (0, "a"),
        (1, "c"),
    ]
    assert [(edge.id, edge.source, edge.destination) for edge in graph.edges()] == [
        (0, 0, 1)
    ]
    assert graph.add_edge(1, 0) == 1
    graph.remove_edge(0)
    assert [(edge.id, edge.source, edge.destination) for edge in graph.edges()] == [
        (0, 1, 0)
    ]
    with pytest.raises(ValueError):
        graph.add_edge(0, 5)
    assert graph.edge_count == 1


def test_from_edges_and_bidirectional_ids():
    graph = rx.Graph.from_edges([(0, 1), (1, 2)])
    assert graph.bfs(0) == [0, 1, 2]
    graph = rx.BidirectionalGraph.from_edges([(0, 1)])
    assert [(edge.id, edge.source, edge.destination) for edge in graph.edges()] == [
        (0, 0, 1),
        (1, 1, 0),
    ]
    graph.remove_edge(1)
    assert graph.edge_count == 0


def test_eager_and_lazy_tables_use_row_ids():
    nodes = pl.DataFrame(
        {"id": pl.Series([0, 1, 2], dtype=pl.UInt64), "name": ["a", "b", "c"]}
    )
    edges = pl.DataFrame(
        {
            "id": pl.Series([0, 1], dtype=pl.UInt64),
            "src": pl.Series([0, 1], dtype=pl.UInt64),
            "dest": pl.Series([1, 2], dtype=pl.UInt64),
        }
    )
    for graph in (
        rx.Graph(nodes, edges),
        rx.Graph.from_lazy(nodes.lazy(), edges.lazy()),
    ):
        assert graph.bfs(0) == [0, 1, 2]
        assert [node.id for node in graph.nodes()] == [0, 1, 2]
        assert [edge.id for edge in graph.edges()] == [0, 1]
        assert graph.out_degrees() == {0: 1, 1: 1, 2: 0}
    with pytest.raises(ValueError):
        rx.Graph(nodes.with_columns(pl.Series("id", [0, 2, 3], dtype=pl.UInt64)), edges)
