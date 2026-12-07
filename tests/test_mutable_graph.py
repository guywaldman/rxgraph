import pytest
import polars as pl
import rxgraph as rxg


def test_incremental_construction_and_mutation_after_search():
    graph = rxg.Graph()
    assert (graph.node_count, graph.edge_count) == (0, 0)
    assert graph.add_node(kind="place") == 0
    graph.add_nodes_from([{}, {"closed": False}, {}])
    graph.add_edge(2, 1, cost=1)
    graph.add_edges_from(iter([(1, 3, {"cost": 2}), (2, 3, {"cost": 5})]))
    assert (graph.node_count, graph.edge_count) == (4, 3)
    assert graph.shortest_path(2, 3) == [2, 3]
    assert graph.bfs(0) == [0]
    assert graph.add_node() == 4
    graph.add_edge(3, 4, cost=3)
    assert graph.shortest_path(2, 4) == [2, 3, 4]


def test_mutable_attributes_reach_search():
    graph = rxg.Graph()
    graph.add_nodes_from([{}, {"closed": False}, {"closed": False}])
    graph.add_edge(0, 1, cost=1)
    graph.add_edge(1, 2, cost=2)
    result = graph.search(
        start_nodes=[0],
        kernel="weighted_budget",
        params={"weight_col": "cost", "budget": 3, "target": 2},
        max_depth=3,
    )
    assert [path.state for path in result.paths] == [{"spent": 3}]
    assert (
        next(node for node in graph.nodes() if node.id == 1).payload["closed"] is False
    )


def test_bidirectional_edges_and_parallel_edges():
    graph = rxg.BidirectionalGraph()
    graph.add_nodes_from([{}, {}, {}, {}])
    graph.add_edges_from([(1, 2), (2, 3), (2, 3)])
    assert (graph.node_count, graph.edge_count) == (4, 6)
    assert graph.shortest_path(3, 1) == [3, 2, 1]
    graph.add_node()
    graph.add_edge(3, 4)
    assert graph.shortest_path(4, 1) == [4, 3, 2, 1]


@pytest.mark.parametrize("after_first_pull", [False, True])
def test_stream_keeps_snapshot_when_graph_changes(after_first_pull):
    graph = rxg.Graph.from_edges(
        [(0, 1, {"cost": 1}), (1, 2, {"cost": 1}), (0, 2, {"cost": 1})]
    )
    options = dict(
        start_nodes=[0],
        kernel="weighted_budget",
        params={"weight_col": "cost", "budget": 10, "target": 2},
        parallel=False,
    )
    stream = graph.search_batches(**options, batch_size=1)
    first = next(stream) if after_first_pull else []
    assert graph.add_node() == 3
    graph.add_edges_from([(0, 3, {"cost": 1}), (3, 2, {"cost": 1})])
    old_paths = [path.nodes for path in first] + [
        path.nodes for batch in stream for path in batch
    ]
    new_paths = [path.nodes for path in graph.search(**options).paths]
    assert sorted(old_paths) == [[0, 1, 2], [0, 2]]
    assert sorted(new_paths) == [[0, 1, 2], [0, 2], [0, 3, 2]]


def test_invalid_reserved_attributes_leave_graph_unchanged():
    graph = rxg.Graph()
    graph.add_node()
    with pytest.raises(ValueError, match="reserved"):
        graph.add_node(id=1)
    with pytest.raises(ValueError, match="reserved"):
        graph.add_edge(0, 0, id=1)
    assert (graph.node_count, graph.edge_count) == (1, 0)


def test_bulk_inputs_are_atomic_when_invalid():
    graph = rxg.Graph()
    graph.add_node()
    with pytest.raises(ValueError, match="reserved"):
        graph.add_nodes_from([{}, {"id": 1}])
    with pytest.raises(ValueError, match="reserved"):
        graph.add_edges_from([(0, 0), (0, 0, {"id": 1})])
    assert (graph.node_count, graph.edge_count) == (1, 0)


def test_invalid_node_ids_are_rejected():
    graph = rxg.Graph()
    graph.add_node()
    with pytest.raises(ValueError):
        graph.add_edge(0, 1)
    with pytest.raises(ValueError):
        graph.remove_node(2)
    assert (graph.node_count, graph.edge_count) == (1, 0)


@pytest.mark.parametrize("graph_type", [rxg.Graph, rxg.BidirectionalGraph])
def test_from_edges_graph_supports_mutation(graph_type):
    graph = graph_type.from_edges([(0, 1)])
    assert graph.add_node() == 2
    graph.add_edge(1, 2)
    assert graph.shortest_path(0, 2) == [0, 1, 2]
    graph.remove_edge(0)
    assert graph.shortest_path(0, 2) is None
    graph.remove_node(1)
    assert (graph.node_count, graph.edge_count) == (2, 0)


def test_bidirectional_removal_keeps_parallel_edges_distinct():
    graph = rxg.BidirectionalGraph.from_edges([(0, 1), (0, 1)])
    graph.remove_edge(0)
    graph.add_node()
    graph.add_edge(1, 2)
    graph.remove_edge(1)
    assert graph.edge_count == 2
    assert graph.shortest_path(2, 1) == [2, 1]


def test_removing_node_preserves_existing_stream_snapshot():
    graph = rxg.Graph.from_edges([(0, 1, {"cost": 1}), (1, 2, {"cost": 1})])
    options = dict(
        start_nodes=[0],
        kernel="weighted_budget",
        params={"weight_col": "cost", "budget": 10, "target": 2},
        parallel=False,
    )
    stream = graph.search_batches(**options, batch_size=1)
    graph.remove_node(1)
    assert [path.nodes for batch in stream for path in batch] == [[0, 1, 2]]
    assert graph.search(**options).paths == []


@pytest.mark.parametrize("source", ["table", "lazy", "parquet"])
def test_table_backed_graph_is_not_mutable(source, tmp_path):
    nodes = pl.DataFrame({"id": [0, 1]}, schema={"id": pl.UInt64})
    edges = pl.DataFrame(
        {"id": [0], "src": [0], "dest": [1]},
        schema={name: pl.UInt64 for name in ("id", "src", "dest")},
    )
    if source == "table":
        graph = rxg.Graph(nodes, edges)
    elif source == "lazy":
        graph = rxg.Graph.from_lazy(nodes.lazy(), edges.lazy())
    else:
        nodes.write_parquet(tmp_path / "nodes.parquet")
        edges.write_parquet(tmp_path / "edges.parquet")
        graph = rxg.Graph.from_parquet(
            tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
        )
    with pytest.raises(TypeError, match="mutat"):
        graph.add_edge(1, 2)
    assert graph.node_count == 2


def test_update_node_preserves_attributes_and_rebuilds():
    graph = rxg.Graph()
    graph.add_node(name="old", closed=False)
    assert next(graph.nodes()).payload["name"] == "old"
    graph.update_node(0, name="new")
    payload = next(graph.nodes()).payload
    assert payload["name"] == "new"
    assert payload["closed"] is False
    with pytest.raises(ValueError):
        graph.update_node(1, name="missing")
    with pytest.raises(ValueError, match="reserved"):
        graph.update_node(0, id=1)
