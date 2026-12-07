import polars as pl
import pytest
import rxgraph as rxg


def graph() -> rxg.Graph:
    nodes = pl.DataFrame(
        {"id": [0, 1, 2, 3, 4]},
        schema={"id": pl.UInt64},
    )
    edges = pl.DataFrame(
        {"id": [0, 1, 2, 3], "src": [0, 0, 1, 2], "dest": [1, 2, 3, 3]},
        schema={"id": pl.UInt64, "src": pl.UInt64, "dest": pl.UInt64},
    )
    return rxg.Graph([("n", nodes)], [("e", edges)])


def test_bfs_dfs_and_reachable_nodes() -> None:
    g = graph()

    assert g.bfs(0) == [0, 1, 2, 3]
    assert g.bfs(0, max_depth=1) == [0, 1, 2]
    assert g.dfs(0) == [0, 1, 3, 2]
    assert g.bfs(4) == [4]


def test_shortest_path() -> None:
    g = graph()

    assert g.shortest_path(0, 3) == [0, 1, 3]
    assert g.shortest_path(3, 0) is None
    assert g.shortest_path(0, 0) == [0]


def test_multi_source_reachability() -> None:
    g = graph()
    assert g.ancestors_many([3, 2, 3]) == [1, 0]
    assert g.descendants_many(iter([1, 0, 1])) == [3, 2]
    assert g.ancestors_many([4]) == []
    assert g.descendants_many([4]) == []
    assert g.ancestors_many([]) == []
    assert g.descendants_many([]) == []
    for method in (g.ancestors_many, g.descendants_many):
        with pytest.raises(ValueError, match="node id 99"):
            method([0, 99])


@pytest.mark.parametrize("table_backed", [False, True])
def test_multi_source_reachability_with_cycles(table_backed: bool) -> None:
    edges = [(0, 1), (0, 1), (0, 2), (1, 3), (2, 3), (3, 1), (3, 3)]
    if table_backed:
        nodes = pl.DataFrame({"id": list(range(5))}, schema={"id": pl.UInt64})
        edge_table = pl.DataFrame(
            {
                "id": list(range(len(edges))),
                "src": [src for src, _ in edges],
                "dest": [dest for _, dest in edges],
            },
            schema={"id": pl.UInt64, "src": pl.UInt64, "dest": pl.UInt64},
        )
        g = rxg.Graph(nodes, edge_table)
    else:
        g = rxg.Graph.from_edges(edges, nodes=[{} for _ in range(5)])
    assert g.ancestors_many([3, 2, 3]) == [1, 0]
    assert g.descendants_many([0, 2, 0]) == [1, 3]
    assert g.ancestors_many([1]) == [0, 3, 2]
    assert g.descendants_many([1]) == [3]
    assert g.ancestors_many([4]) == []
    assert g.descendants_many([4]) == []
    assert g.ancestors_many([]) == []
    assert g.descendants_many([]) == []


def test_degrees_and_components() -> None:
    g = graph()

    assert g.out_degrees() == {0: 2, 1: 1, 2: 1, 3: 0, 4: 0}
    assert g.in_degrees() == {0: 0, 1: 1, 2: 1, 3: 2, 4: 0}
    assert g.degrees() == {0: 2, 1: 2, 2: 2, 3: 2, 4: 0}
    assert g.weakly_connected_components() == [[0, 1, 2, 3], [4]]


def test_string_id_dataframe_graph_is_rejected() -> None:
    nodes = pl.DataFrame({"id": ["a", "b", "c"]})
    edges = pl.DataFrame({"id": ["ab", "bc"], "src": ["a", "b"], "dest": ["b", "c"]})
    with pytest.raises(ValueError):
        rxg.Graph(nodes, edges)


def test_missing_node_errors_are_informative() -> None:
    with pytest.raises(ValueError, match="node id 99"):
        graph().bfs(99)
