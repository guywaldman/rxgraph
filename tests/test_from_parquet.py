import polars as pl
import rxgraph as rxg


def _write_tables(tmp_path):
    nodes = pl.DataFrame(
        {
            "id": [0, 1, 2, 3, 4],
            "unused": ["x"] * 5,
        },
        schema={"id": pl.UInt64, "unused": pl.String},
    )
    edges = pl.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "src_id": [0, 1, 0, 4],
            "dest_id": [1, 2, 2, 3],
            "cost": [1, 1, 5, 1],
        },
        schema={
            "id": pl.UInt64,
            "src_id": pl.UInt64,
            "dest_id": pl.UInt64,
            "cost": pl.UInt64,
        },
    )
    node_path = tmp_path / "nodes.parquet"
    edge_path = tmp_path / "edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    return node_path, edge_path


def _search(graph):
    return graph.search(
        start_nodes=[0],
        kernel="weighted_budget",
        params={"weight_col": "cost", "budget": 2, "target": 2},
        max_paths=5,
        strategy="bfs",
        parallel=False,
    )


def test_from_parquet_eager_is_default(tmp_path) -> None:
    nodes, edges = _write_tables(tmp_path)
    explicit = rxg.Graph.from_parquet(nodes, edges, payloads="eager")
    default = rxg.Graph.from_parquet(nodes, edges)

    assert [p.nodes for p in _search(default).paths] == [[0, 1, 2]]
    assert [p.nodes for p in _search(default).paths] == [
        p.nodes for p in _search(explicit).paths
    ]


def test_lazy_parquet_payloads_are_rejected(tmp_path) -> None:
    import pytest

    nodes, edges = _write_tables(tmp_path)
    with pytest.raises(ValueError, match="payloads must be 'eager'"):
        rxg.Graph.from_parquet(nodes, edges, payloads="lazy")
