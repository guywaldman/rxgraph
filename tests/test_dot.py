import polars as pl
import rxgraph as rx


def test_dot_labels_escaping_parallel_edges_and_isolated_nodes():
    graph = rx.Graph.from_edges(
        [('a"\\\n', "b"), ('a"\\\n', "b"), ("b", "b")],
        nodes=["isolated"],
    )
    dot = graph.to_dot()
    assert 'label="a\\"\\\\\\n"' in dot
    assert 'label="isolated"' in dot
    assert dot.count(" -> ") == 3
    assert repr(graph) == "Graph(nodes=3, edges=3)"


def test_dot_uses_bidirectional_topology_and_logical_edge_ids():
    graph = rx.BidirectionalGraph.from_edges([("a", "b")])
    dot = graph.to_dot()
    assert dot.count(" -> ") == 2
    assert dot.count('[label="0"]') == 2
    assert repr(graph) == "BidirectionalGraph(nodes=2, edges=2)"


def test_dot_works_with_lazy_tables():
    nodes = pl.DataFrame({"id": ["a", "b"]}).lazy()
    edges = pl.DataFrame({"id": ["e"], "src": ["a"], "dest": ["b"]}).lazy()
    assert rx.Graph.from_lazy(nodes, edges).to_dot() == (
        'digraph {\n    n0 [label="a"];\n    n1 [label="b"];\n'
        '    n0 -> n1 [label="e"];\n}\n'
    )
