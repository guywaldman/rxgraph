import os
import tempfile
from pathlib import Path

import polars as pl
import pytest

REQUIRE_PLUGIN = "RXGRAPH_REQUIRE_KERNEL_PLUGIN_EXAMPLE"


def _import_plugin():
    try:
        import rxgraph_hop_budget as rxg
    except (ModuleNotFoundError, ImportError) as exc:
        if os.environ.get(REQUIRE_PLUGIN):
            raise AssertionError(
                "example extension rxgraph_hop_budget was not built"
            ) from exc
        pytest.skip("example extension rxgraph_hop_budget not built")
    return rxg


def _assert_hop_budget_search(rxg) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        nodes = tmp / "nodes.parquet"
        edges = tmp / "edges.parquet"

        pl.DataFrame(
            {
                "id": pl.Series([0, 1, 2, 3], dtype=pl.UInt64),
                "profile": [
                    {"target": False},
                    {"target": False},
                    {"target": True},
                    {"target": False},
                ],
            }
        ).write_parquet(nodes)
        pl.DataFrame(
            {
                "id": pl.Series([0, 1, 2], dtype=pl.UInt64),
                "src": pl.Series([0, 1, 2], dtype=pl.UInt64),
                "dest": pl.Series([1, 2, 3], dtype=pl.UInt64),
                "policy": [
                    {"enabled": True, "hop_costs": [1]},
                    {"enabled": True, "hop_costs": [1, 1]},
                    {"enabled": True, "hop_costs": [1]},
                ],
            }
        ).write_parquet(edges)

        graph = rxg.Graph.from_parquet(nodes, edges, payloads="eager")
        result = graph.search(
            start_nodes=[0],
            kernel="hop_budget",
            params={
                "max_hops": 10,
                "profile_col": "profile",
                "policy_col": "policy",
            },
            max_paths=10,
            parallel=False,
        )
        with graph.search_batches(
            start_nodes=[0],
            kernel="hop_budget",
            params={"max_hops": 10, "profile_col": "profile", "policy_col": "policy"},
            max_paths=10,
            parallel=False,
            batch_size=1,
        ) as stream:
            streamed = [path for batch in stream for path in batch]
        assert streamed == result.paths

    assert result.paths[0].nodes == [0, 1, 2]
    assert result.paths[0].edges == [0, 1]
    assert result.paths[0].state == {"hops": 3}


def test_rust_kernel_plugin_import_after_rxgraph_e2e() -> None:
    import rxgraph as base_rxg

    rxg = _import_plugin()

    assert rxg.Graph is not base_rxg.Graph
    _assert_hop_budget_search(rxg)


def test_rust_kernel_plugin_example_e2e() -> None:
    _assert_hop_budget_search(_import_plugin())


def test_implicit_graph_preserves_callback_exception() -> None:
    rxg = _import_plugin()

    class NeighborError(Exception):
        pass

    def neighbors(_point):
        raise NeighborError("neighbor lookup failed")

    with pytest.raises(NeighborError, match="neighbor lookup failed"):
        rxg.find_implicit_path(neighbors, (0, 0), (1, 0), max_depth=2)


def test_graph_errors_do_not_repeat_wrapped_messages() -> None:
    rxg = _import_plugin()
    nodes = pl.DataFrame({"id": [1, 1]}, schema={"id": pl.UInt64})
    edges = pl.DataFrame(
        {"id": [0], "src": [0], "dest": [0]},
        schema={key: pl.UInt64 for key in ("id", "src", "dest")},
    )
    with pytest.raises(ValueError) as exc:
        rxg.Graph(nodes, edges)
    assert str(exc.value).count("node ID must equal row index") == 1
