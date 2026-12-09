import pytest

from benches.compare_topology import summarize


def sample(library, *, digest="3:abc:def", edges=4, incoming_digest="0:zero"):
    return {
        "run": 0,
        "seed": 20261208,
        "nodes": 4,
        "shape": "chain",
        "order": "sorted",
        "operation": "bfs",
        "library": library,
        "edges": edges,
        "digest": digest,
        "incoming_digest": incoming_digest,
        "result_count": 3,
        "search_seconds": 0.01,
        "graph_rss_delta_bytes": 2_000_000,
        "peak_rss_bytes": 5_000_000,
        "prepare_seconds": 0.0,
    }


def test_matching_results_are_summarized():
    rows = summarize(
        [sample("rxgraph"), sample("petgraph")], [(4, "chain", "sorted", "bfs")]
    )
    assert rows[0]["rxgraph_ms"] == 10
    assert rows[0]["petgraph_graph_mb"] == 2
    assert rows[0]["result_count"] == 3


@pytest.mark.parametrize(
    "change", [{"digest": "wrong"}, {"edges": 5}, {"incoming_digest": "wrong"}]
)
def test_different_results_are_rejected(change):
    with pytest.raises(RuntimeError, match="outputs differ"):
        summarize(
            [sample("rxgraph"), sample("petgraph", **change)],
            [(4, "chain", "sorted", "bfs")],
        )


def test_different_shuffles_are_compared_within_each_paired_run():
    rows = [sample("rxgraph"), sample("petgraph")]
    for row in rows:
        row["order"] = "shuffled"
    for library in ("rxgraph", "petgraph"):
        row = sample(library, digest="different-order")
        row.update(run=1, seed=20261209, order="shuffled")
        rows.append(row)
    assert summarize(rows, [(4, "chain", "shuffled", "bfs")])[0]["result_count"] == 3


def test_sorted_runs_cannot_change_output():
    rows = [sample("rxgraph"), sample("petgraph")]
    for library in ("rxgraph", "petgraph"):
        row = sample(library, digest="different-output")
        row.update(run=1, seed=20261209)
        rows.append(row)
    with pytest.raises(RuntimeError, match="outputs differ between runs"):
        summarize(rows, [(4, "chain", "sorted", "bfs")])
