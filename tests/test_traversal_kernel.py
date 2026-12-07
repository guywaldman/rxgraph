import polars as pl
import pytest
import rxgraph as rxg


def options(target, weight="cost"):
    return {
        "kernel": "weighted_budget",
        "params": {"weight_col": weight, "budget": 100, "target": target},
    }


@pytest.mark.parametrize("method", ["search", "search_first"])
def test_search_timeout(method):
    graph = rxg.Graph.from_edges([("a", "b", {"cost": 1})])
    search = getattr(graph, method)
    with pytest.raises(TimeoutError, match="search timed out"):
        search(start_nodes=["a"], timeout=0, **options("b"))
    result = search(start_nodes=["a"], timeout=1.5, **options("b"))
    path = result if method == "search_first" else result.paths[0]
    assert path.nodes == ["a", "b"]


@pytest.mark.parametrize("timeout", [-0.1, float("nan"), float("inf"), 1e300])
def test_invalid_timeout(timeout):
    graph = rxg.Graph.from_edges([("a", "b", {"cost": 1})])
    with pytest.raises(ValueError, match="timeout"):
        graph.search(start_nodes=["a"], timeout=timeout, **options("b"))


def test_search_requires_named_kernel_and_rejects_removed_dsl_arguments():
    graph = rxg.Graph.from_edges([("a", "b", {"cost": 1})])
    with pytest.raises(TypeError, match="kernel"):
        graph.search(start_nodes=["a"])
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        graph.search(start_nodes=["a"], visit=pl.lit(True), **options("b"))


def test_search_result_objects_do_not_expose_internals():
    result = rxg.Graph.from_edges([("a", "b", {"cost": 1})]).search(
        start_nodes=["a"], **options("b")
    )
    path = result.paths[0]
    for obj in (result, path):
        assert not hasattr(obj, "__dict__")
        assert not hasattr(obj, "_inner")
    assert not hasattr(path, "_id_to_label")
    assert not hasattr(path, "_edge_id_to_label")
    assert path.nodes == ["a", "b"]
    assert path.edges == [0]


def test_bidirectional_search_maps_reverse_edges_to_original_ids():
    graph = rxg.BidirectionalGraph.from_edges(
        [(1, 2, {"cost": 1}), (2, 3, {"cost": 1})]
    )
    path = graph.search(start_nodes=[3], max_depth=2, **options(1)).paths[0]
    assert path.nodes == [3, 2, 1]
    assert path.edges == [1, 0]


def test_search_docstrings_include_high_level_params():
    for name in ("kernel", "params", "intermediate_states"):
        assert name in rxg.Graph.search.__doc__


def test_parallel_bfs_matches_serial_bfs():
    graph = rxg.Graph.from_edges(
        [
            (0, 1, {"cost": 1}),
            (0, 2, {"cost": 1}),
            (1, 3, {"cost": 1}),
            (2, 3, {"cost": 1}),
        ]
    )
    kw = dict(start_nodes=[0], max_depth=2, strategy="bfs", **options(3))
    serial = graph.search(**kw, parallel=False)
    parallel = graph.search(**kw, parallel=True)
    assert {tuple(p.nodes) for p in parallel.paths} == {
        tuple(p.nodes) for p in serial.paths
    }
    assert parallel.stats.evaluated_edges == serial.stats.evaluated_edges
    assert parallel.stats.accepted_edges == serial.stats.accepted_edges


def test_graph_schema_errors_are_informative() -> None:
    nodes = pl.DataFrame(
        {"id": ["0"]},
        schema={"id": pl.String},
    )
    edges = pl.DataFrame(
        {"id": ["e"], "src": [0], "dest": [0]},
        schema={"id": pl.String, "src": pl.UInt64, "dest": pl.UInt64},
    )

    with pytest.raises(
        ValueError,
        match="same ID type",
    ):
        rxg.Graph([("n", nodes)], [("e", edges)])


def test_search_first_is_stable_and_needs_no_limit():
    graph = rxg.Graph.from_edges([("a", "b", {"cost": 1}), ("a", "c", {"cost": 1})])
    assert [
        graph.search_first(start_nodes=["a"], **options("b")).nodes for _ in range(4)
    ] == [["a", "b"]] * 4


def test_max_visits_per_node_counts_total_occurrences():
    graph = rxg.Graph.from_edges([("a", "b", {"cost": 1}), ("b", "a", {"cost": 1})])
    result = graph.search(
        start_nodes=["a"],
        max_depth=2,
        max_paths=1,
        max_visits_per_node=2,
        **options("a"),
    )
    assert result.paths[0].nodes == ["a", "b", "a"]
    with pytest.raises(RuntimeError, match="max_visits_per_node"):
        graph.search(start_nodes=["a"], max_visits_per_node=0, **options("a"))


@pytest.mark.parametrize("strategy", ["bfs", "dfs"])
@pytest.mark.parametrize("limit", [0, 1, 2])
def test_max_visits_per_cycle_for_native_search_and_streams(strategy, limit):
    graph = rxg.Graph.from_edges(
        [
            ("a", "b", {"weight": 1}),
            ("b", "a", {"weight": 1}),
            ("a", "goal", {"weight": 1}),
        ]
    )
    kw = dict(
        start_nodes=["a"],
        max_depth=7,
        max_visits_per_node=10,
        max_visits_per_cycle=limit,
        strategy=strategy,
        parallel=False,
        **options("goal", "weight"),
    )
    expected = {
        tuple(["a"] + ["b", "a"] * cycles + ["goal"]) for cycles in range(limit + 1)
    }
    assert {tuple(p.nodes) for p in graph.search(**kw).paths} == expected
    assert graph.search_first(
        start_nodes=["a"],
        max_visits_per_node=10,
        max_visits_per_cycle=limit,
        **options("goal", "weight"),
    ).nodes == ["a", "goal"]
    with graph.search_batches(**kw, batch_size=1) as stream:
        assert {tuple(p.nodes) for batch in stream for p in batch} == expected


def test_max_visits_per_cycle_with_lazy_parquet(tmp_path) -> None:
    nodes = tmp_path / "nodes.parquet"
    edges = tmp_path / "edges.parquet"
    pl.DataFrame({"id": [0, 1, 2]}, schema={"id": pl.UInt64}).write_parquet(nodes)
    pl.DataFrame(
        {"id": [0, 1, 2], "src": [0, 1, 0], "dest": [1, 0, 2], "cost": [1, 1, 1]},
        schema={key: pl.UInt64 for key in ("id", "src", "dest", "cost")},
    ).write_parquet(edges)
    graph = rxg.Graph.from_parquet(nodes, edges, payloads="lazy")
    options = dict(
        start_nodes=[0],
        kernel="weighted_budget",
        params={"weight_col": "cost", "budget": 10, "target": 2},
        max_depth=7,
        max_visits_per_node=10,
        max_visits_per_cycle=1,
        parallel=False,
    )
    expected = {(0, 2), (0, 1, 0, 2)}
    assert {tuple(path.nodes) for path in graph.search(**options).paths} == expected
    with graph.search_batches(**options, batch_size=1) as stream:
        assert {tuple(path.nodes) for batch in stream for path in batch} == expected
