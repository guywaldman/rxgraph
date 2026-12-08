import polars as pl
import rxgraph as rx


def test_dot_labels_parallel_edges_and_isolated_nodes():
    graph = rx.Graph.from_edges([(0, 1), (0, 1), (1, 1)], nodes=[{}, {}, {}])
    dot = graph.to_dot()
    assert 'n2 [label="2"]' in dot
    assert dot.count(" -> ") == 3
    assert repr(graph) == "Graph(nodes=3, edges=3)"


def test_dot_uses_bidirectional_topology_and_local_edge_ids():
    graph = rx.BidirectionalGraph.from_edges([(0, 1)])
    dot = graph.to_dot()
    assert dot.count(" -> ") == 2
    assert 'n0 -> n1 [label="0"]' in dot
    assert 'n1 -> n0 [label="1"]' in dot
    assert repr(graph) == "BidirectionalGraph(nodes=2, edges=2)"


def test_dot_works_with_lazy_tables():
    nodes = pl.DataFrame({"id": [0, 1]}, schema={"id": pl.UInt64}).lazy()
    edges = pl.DataFrame(
        {"id": [0], "src": [0], "dest": [1]},
        schema={"id": pl.UInt64, "src": pl.UInt64, "dest": pl.UInt64},
    ).lazy()
    assert rx.Graph.from_lazy(nodes, edges).to_dot() == (
        'digraph {\n    n0 [label="0"];\n    n1 [label="1"];\n'
        '    n0 -> n1 [label="0"];\n}\n'
    )


def test_dot_includes_node_and_edge_payloads():
    graph = rx.Graph.from_edges(
        [(0, 1, {"fare": 12})],
        nodes=[{"name": "Home"}, {"name": "Airport"}],
    )
    assert graph.to_dot() == (
        "digraph {\n"
        "    n0 [label=\"0: {'name': 'Home'}\"];\n"
        "    n1 [label=\"1: {'name': 'Airport'}\"];\n"
        "    n0 -> n1 [label=\"0: {'fare': 12}\"];\n"
        "}\n"
    )


def test_dot_reads_lazy_and_parquet_payloads(tmp_path):
    nodes = pl.DataFrame({"id": [0, 1], "name": ["Home", "Airport"]}).with_columns(
        pl.col("id").cast(pl.UInt64)
    )
    edges = pl.DataFrame(
        {"id": [0], "src": [0], "dest": [1], "fare": [12]}
    ).with_columns(pl.col("id", "src", "dest").cast(pl.UInt64))
    expected = rx.Graph(nodes, edges).to_dot()
    assert rx.Graph.from_lazy(nodes.lazy(), edges.lazy()).to_dot() == expected
    node_path, edge_path = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    assert (
        rx.Graph.from_parquet(node_path, edge_path, payloads="lazy").to_dot()
        == expected
    )


def test_dot_escapes_payloads():
    graph = rx.Graph.from_edges([], nodes=[{"name": 'a"b\\c\nd'}])
    assert (
        graph.to_dot()
        == "digraph {\n    n0 [label=\"0: {'name': 'a\\\"b\\\\\\\\c\\\\nd'}\"];\n}\n"
    )


def test_dot_includes_payloads_for_both_directions():
    graph = rx.BidirectionalGraph.from_edges([(0, 1, {"fare": 12})])
    dot = graph.to_dot()
    assert "n0 -> n1 [label=\"0: {'fare': 12}\"]" in dot
    assert "n1 -> n0 [label=\"1: {'fare': 12}\"]" in dot
