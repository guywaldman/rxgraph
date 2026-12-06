import polars as pl
import pytest
import rxgraph as rxg


@pytest.mark.parametrize("strategy", ["bfs", "dfs"])
@pytest.mark.parametrize("parallel", [False, True])
def test_emit_continues_and_stop_emits_once(strategy, parallel):
    graph = rxg.Graph.from_edges(
        [
            ("a", "b", {"kind": "match"}),
            ("b", "c", {"kind": "match"}),
            ("c", "d", {"kind": "match"}),
        ]
    )
    options = dict(
        start_nodes=["a"],
        emit=pl.col("edge.kind") == "match",
        stop=pl.col("dest.id") == graph.node_id("d"),
        next_state={"steps": pl.col("state.steps") + 1},
        initial_state={"steps": 0},
        strategy=strategy,
        parallel=parallel,
        intermediate_states=True,
    )
    result = graph.search(**options)
    assert [path.nodes for path in result.paths] == [
        ["a", "b"],
        ["a", "b", "c"],
        ["a", "b", "c", "d"],
    ]
    assert [path.state for path in result.paths] == [
        {"steps": 1},
        {"steps": 2},
        {"steps": 3},
    ]
    assert result.paths[0].intermediate_states == [{"steps": 0}, {"steps": 1}]
    assert result.stats.stopped_paths == 1
    assert len(graph.search(**options, max_paths=2).paths) == 2
    assert [p.state for p in graph.search(**options, max_depth=2).paths] == [
        {"steps": 1},
        {"steps": 2},
    ]


def test_emit_only_search_and_kernel_and_search_first():
    graph = rxg.Graph.from_edges([("a", "b"), ("b", "c"), ("c", "d")])
    emit = pl.col("dest.id") != graph.node_id("a")
    result = graph.search(start_nodes=["a"], emit=emit, max_depth=2)
    assert [path.nodes for path in result.paths] == [["a", "b"], ["a", "b", "c"]]
    assert graph.search_first(start_nodes=["a"], emit=emit).nodes == ["a", "b"]
    kernel = rxg.Kernel(emit=emit)
    assert [p.nodes for p in graph.search(start_nodes=["a"], kernel=kernel).paths] == [
        ["a", "b"],
        ["a", "b", "c"],
        ["a", "b", "c", "d"],
    ]
    with pytest.raises(ValueError, match="either kernel"):
        graph.search(start_nodes=["a"], kernel=kernel, emit=emit)


def test_emit_loads_referenced_columns_from_lazy_graph():
    nodes = pl.DataFrame(
        {"id": [0, 1, 2], "kind": ["start", "match", "match"]},
        schema={"id": pl.UInt64, "kind": pl.String},
    )
    edges = pl.DataFrame(
        {"id": [0, 1], "src": [0, 1], "dest": [1, 2]},
        schema={"id": pl.UInt64, "src": pl.UInt64, "dest": pl.UInt64},
    )
    graph = rxg.Graph.from_lazy(nodes.lazy(), edges.lazy())
    result = graph.search(start_nodes=[0], emit=pl.col("dest.kind") == "match")
    assert [path.nodes for path in result.paths] == [[0, 1], [0, 1, 2]]
