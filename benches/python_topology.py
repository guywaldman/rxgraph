"""Measure Python graph construction and shortest paths in isolated processes."""

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from itertools import pairwise

OFFSETS = (1, 7, 97, 997)
CASES = ("build", "direct", "two-hop", "long")


def measure(case: str, nodes: int) -> None:
    import rxgraph

    edges = [
        (src, src + offset)
        for src in range(nodes)
        for offset in OFFSETS
        if src + offset < nodes
    ]
    started = time.perf_counter_ns()
    graph = rxgraph.Graph.from_edges(edges)
    assert graph.node_count == nodes and graph.edge_count == len(edges)
    elapsed = time.perf_counter_ns() - started
    if case != "build":
        target = {"direct": 1, "two-hop": 2, "long": nodes - 1}[case]
        graph.shortest_path(0, target)
        samples = []
        for _ in range(7 if case == "long" else 101):
            started = time.perf_counter_ns()
            path = graph.shortest_path(0, target)
            samples.append(time.perf_counter_ns() - started)
        assert path is not None and path[0] == 0 and path[-1] == target
        assert all(b - a in OFFSETS for a, b in pairwise(path))
        if case != "long":
            assert len(path) == (2 if case == "direct" else 3)
        elapsed = statistics.median(samples)
    print(json.dumps({"case": case, "nodes": nodes, "elapsed_ns": elapsed}))


def sample(case: str, nodes: int) -> dict:
    env = os.environ.copy()
    env.update(RAYON_NUM_THREADS="1", POLARS_MAX_THREADS="1")
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            [sys.executable, __file__, "--nodes", str(nodes), "--worker", case],
            stdout=output,
            stderr=errors,
            env=env,
        )
        try:
            _, status, usage = os.wait4(process.pid, 0)
        except BaseException:
            process.terminate()
            process.wait()
            raise
        process.returncode = os.waitstatus_to_exitcode(status)
        output.seek(0)
        errors.seek(0)
        if process.returncode:
            raise RuntimeError(f"{case}: {errors.read().decode()}")
        result = json.load(output)
        result["peak_rss_bytes"] = usage.ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=250_000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("peak RSS measurement requires macOS or Linux")
    if args.nodes < 3 or args.runs < 1:
        parser.error("nodes must be at least 3 and runs must be positive")
    if args.worker:
        measure(args.worker, args.nodes)
        return
    results = []
    for run in range(args.runs):
        cases = list(CASES)
        random.Random(run).shuffle(cases)
        for case in cases:
            result = sample(case, args.nodes)
            results.append(result)
            print(f"{case} run {run + 1}/{args.runs}", file=sys.stderr, flush=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("case", "nodes", "median_ms", "max_rss_mb"))
    for case in CASES:
        rows = [row for row in results if row["case"] == case]
        writer.writerow(
            (
                case,
                args.nodes,
                f"{statistics.median(row['elapsed_ns'] for row in rows) / 1_000_000:.6f}",
                f"{statistics.median(row['peak_rss_bytes'] for row in rows) / 1_000_000:.1f}",
            )
        )


if __name__ == "__main__":
    main()
