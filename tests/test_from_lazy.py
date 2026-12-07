import polars as pl
import pytest
import rxgraph as rxg


def _tables() -> tuple[pl.DataFrame, pl.DataFrame]:
    nodes = pl.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "score": [10, 20, 30, 40],
            "name": ["a", "b", "c", "d"],
            "unused": ["x" * 32] * 4,
        },
        schema={
            "id": pl.UInt64,
            "score": pl.Int64,
            "name": pl.String,
            "unused": pl.String,
        },
    )
    edges = pl.DataFrame(
        {
            "id": [0, 1, 2],
            "src": [0, 1, 2],
            "dest": [1, 2, 3],
            "weight": [1, 2, 3],
        },
        schema={
            "id": pl.UInt64,
            "src": pl.UInt64,
            "dest": pl.UInt64,
            "weight": pl.UInt64,
        },
    )
    return nodes, edges


def _search_kwargs(strategy: str) -> dict:
    return dict(
        start_nodes=[0],
        kernel="weighted_budget",
        params={"weight_col": "weight", "budget": 10, "target": 3},
        columns=["score", "weight"],
        strategy=strategy,
        max_paths=10,
    )


def _paths(result) -> list[tuple[list, dict]]:
    return [(p.nodes, p.state) for p in result.paths]


@pytest.mark.parametrize("strategy", ["bfs", "dfs"])
def test_from_lazy_matches_eager(strategy: str) -> None:
    nodes, edges = _tables()
    eager = rxg.Graph(nodes, edges)
    lazy = rxg.Graph.from_lazy(nodes.lazy(), edges.lazy())

    assert lazy.node_count == eager.node_count
    assert lazy.edge_count == eager.edge_count

    kw = _search_kwargs(strategy)
    assert _paths(lazy.search(**kw)) == _paths(eager.search(**kw))


@pytest.mark.parametrize("lazy", [False, True])
def test_traversal_rejects_unknown_table_backed_node(lazy: bool) -> None:
    nodes, edges = _tables()
    graph = (
        rxg.Graph.from_lazy(nodes.lazy(), edges.lazy())
        if lazy
        else rxg.Graph(nodes, edges)
    )

    assert graph.bfs(2) == [2, 3]
    for missing in (99, -1, 1 << 64):
        with pytest.raises(ValueError, match="node id"):
            graph.bfs(missing)


def test_from_lazy_projects_only_referenced_columns() -> None:
    nodes, edges = _tables()
    lazy = rxg.Graph.from_lazy(nodes.lazy(), edges.lazy())

    # No payload loaded until a search runs.
    assert lazy._loaded_node_cols == frozenset()
    assert lazy._loaded_edge_cols == frozenset()

    lazy.search(**_search_kwargs("bfs"))

    # Only the explicitly requested columns are materialized.
    assert lazy._loaded_node_cols == frozenset({"score"})
    assert lazy._loaded_edge_cols == frozenset({"weight"})


def test_from_lazy_reprojects_when_columns_change() -> None:
    nodes, edges = _tables()
    lazy = rxg.Graph.from_lazy(nodes.lazy(), edges.lazy())

    options = _search_kwargs("bfs")
    lazy.search(**options)
    assert lazy._loaded_node_cols == frozenset({"score"})

    options["columns"] = ["name", "weight"]
    lazy.search(**options)
    assert lazy._loaded_node_cols == frozenset({"name"})


def test_from_lazy_requires_explicit_columns() -> None:
    nodes, edges = _tables()
    lazy = rxg.Graph.from_lazy(nodes.lazy(), edges.lazy())
    options = _search_kwargs("bfs")
    del options["columns"]
    with pytest.raises(ValueError, match="requires 'columns"):
        lazy.search(**options)


def test_from_lazy_supports_topology_only_queries() -> None:
    nodes, edges = _tables()
    lazy = rxg.Graph.from_lazy(nodes.lazy(), edges.lazy())

    assert lazy.bfs(0) == [0, 1, 2, 3]
    assert lazy.bfs(0) == [0, 1, 2, 3]
    assert lazy.out_degrees() == {0: 1, 1: 1, 2: 1, 3: 0}


def test_from_lazy_without_optional_type_column() -> None:
    nodes, edges = _tables()
    # Add a string ``type`` column to exercise the optional-topology-column path.
    nodes = nodes.with_columns(pl.lit("node").alias("type"))
    edges = edges.with_columns(pl.lit("edge").alias("type"))

    lazy = rxg.Graph.from_lazy(nodes.lazy(), edges.lazy())
    eager = rxg.Graph(nodes, edges)
    kw = _search_kwargs("bfs")
    assert _paths(lazy.search(**kw)) == _paths(eager.search(**kw))
