import pytest
import polars as pl
import rxgraph as rxg


def test_incremental_construction_and_mutation_after_search():
    graph = rxg.Graph()
    assert graph.node_count == 0
    assert graph.edge_count == 0

    graph.add_node("isolated", kind="place")
    graph.add_nodes_from([10, ("a", {"closed": False})])
    graph.add_edge("a", 10, cost=1)
    graph.add_edges_from(iter([(10, "b", {"cost": 2}), ("a", "b", {"cost": 5})]))

    assert graph.node_count == 4
    assert graph.edge_count == 3
    assert graph.shortest_path("a", "b") == ["a", "b"]
    assert graph.bfs("isolated") == ["isolated"]
    old_a_id, old_b_id = graph.node_id("a"), graph.node_id("b")

    graph.add_edge("b", "c", cost=3)
    assert graph.node_count == 5
    assert graph.edge_count == 4
    assert graph.shortest_path("a", "c") == ["a", "b", "c"]
    assert (graph.node_id("a"), graph.node_id("b")) == (old_a_id, old_b_id)


def test_mutable_attributes_reach_search_and_node_updates():
    graph = rxg.Graph()
    graph.add_nodes_from([("b", {"closed": False}), ("c", {"closed": False})])
    graph.add_edge("a", "b", cost=1)
    graph.add_edge("b", "c", cost=2)

    def search():
        return graph.search(
            start_nodes=["a"],
            kernel="weighted_budget",
            params={"weight_col": "cost", "budget": 3, "target": "c"},
            max_depth=3,
        ).paths

    assert [path.state for path in search()] == [{"spent": 3}]
    graph.add_node("b", closed=True)
    assert (
        next(node for node in graph.nodes() if node.id == "b").payload["closed"] is True
    )
    assert [path.state for path in search()] == [{"spent": 3}]
    graph.add_node("b", closed=False)
    assert (
        next(node for node in graph.nodes() if node.id == "b").payload["closed"]
        is False
    )


def test_bidirectional_edges_and_parallel_edges():
    graph = rxg.BidirectionalGraph()
    graph.add_node("isolated")
    graph.add_edges_from([("a", "b"), ("b", "c"), ("b", "c")])
    assert graph.node_count == 4
    assert graph.edge_count == 6
    assert graph.shortest_path("c", "a") == ["c", "b", "a"]
    graph.add_edge("c", "d")
    assert graph.shortest_path("d", "a") == ["d", "c", "b", "a"]


@pytest.mark.parametrize("after_first_pull", [False, True])
def test_stream_keeps_snapshot_when_graph_changes(after_first_pull):
    graph = rxg.Graph()
    graph.add_edges_from(
        [("a", "b", {"cost": 1}), ("b", "t", {"cost": 1}), ("a", "t", {"cost": 1})]
    )
    options = dict(
        start_nodes=["a"],
        kernel="weighted_budget",
        params={"weight_col": "cost", "budget": 10, "target": graph.node_id("t")},
        parallel=False,
    )
    stream = graph.search_batches(**options, batch_size=1)
    first = next(stream) if after_first_pull else []
    graph.add_edges_from([("a", "c", {"cost": 1}), ("c", "t", {"cost": 1})])

    old_paths = [path.nodes for path in first] + [
        path.nodes for batch in stream for path in batch
    ]
    new_paths = [path.nodes for path in graph.search(**options).paths]
    assert sorted(old_paths) == [["a", "b", "t"], ["a", "t"]]
    assert sorted(new_paths) == [["a", "b", "t"], ["a", "c", "t"], ["a", "t"]]


def test_invalid_reserved_attributes_leave_graph_unchanged():
    graph = rxg.Graph()
    graph.add_node("a")
    with pytest.raises(ValueError, match="reserved"):
        graph.add_node("invalid", id=1)
    with pytest.raises(ValueError, match="reserved"):
        graph.add_edge("a", "invalid", id=1)
    assert graph.node_count == 1
    assert graph.edge_count == 0


def test_bulk_inputs_are_atomic_when_invalid():
    graph = rxg.Graph()
    graph.add_node("a")
    with pytest.raises(ValueError, match="reserved"):
        graph.add_nodes_from(["b", ("invalid", {"id": 1})])
    with pytest.raises(ValueError, match="reserved"):
        graph.add_edges_from([("a", "b"), ("a", "invalid", {"id": 1})])
    assert graph.node_count == 1
    assert graph.edge_count == 0


def test_tuple_labels_and_duplicate_nodes():
    graph = rxg.Graph()
    label = ("tuple", 5)
    graph.add_nodes_from([label, label])
    graph.add_edge(label, "end")
    assert graph.node_count == 2
    assert graph.shortest_path(label, "end") == [label, "end"]


@pytest.mark.parametrize("graph_type", [rxg.Graph, rxg.BidirectionalGraph])
def test_from_edges_graph_supports_mutation(graph_type):
    graph = graph_type.from_edges([("a", "b")])
    graph.add_node("c")
    graph.add_edge("b", "c")
    assert graph.shortest_path("a", "c") == ["a", "b", "c"]
    graph.remove_edge("a", "b")
    assert graph.shortest_path("a", "c") is None
    graph.remove_node("b")
    assert graph.node_count == 2
    assert graph.edge_count == 0


def test_bidirectional_removal_keeps_parallel_edges_distinct():
    graph = rxg.BidirectionalGraph.from_edges([("a", "b"), ("a", "b")])
    graph.remove_edge("a", "b")
    graph.add_edge("b", "c")
    graph.remove_edge("b", "a")
    assert graph.edge_count == 2
    assert graph.shortest_path("c", "b") == ["c", "b"]


def test_removing_node_preserves_existing_stream_snapshot():
    graph = rxg.Graph.from_edges([("a", "b", {"cost": 1}), ("b", "t", {"cost": 1})])
    options = dict(
        start_nodes=["a"],
        kernel="weighted_budget",
        params={"weight_col": "cost", "budget": 10, "target": graph.node_id("t")},
        parallel=False,
    )
    stream = graph.search_batches(**options, batch_size=1)
    graph.remove_node("b")
    assert [path.nodes for batch in stream for path in batch] == [["a", "b", "t"]]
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
