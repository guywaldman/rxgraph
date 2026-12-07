"""Run the topology benchmarks in fresh processes and report median times and RSS."""

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--rxgraph-bin", required=True, help="built petgraph_memory benchmark"
)
parser.add_argument(
    "--igraph-bin", required=True, help="built igraph_comparison executable"
)
parser.add_argument(
    "--nodes",
    type=int,
    nargs="+",
    default=[1_000_000, 5_000_000, 20_000_000, 40_000_000],
)
parser.add_argument("--runs", type=int, default=3)
args = parser.parse_args()
if args.runs < 1 or any(n < 1 for n in args.nodes):
    parser.error("node counts and runs must be positive")

rows = []
for n in args.nodes:
    for repeat in range(args.runs):
        cases = ["rxgraph", "petgraph", "igraph"]
        random.Random(7 + repeat).shuffle(cases)
        for operation in ("build", "search"):
            for case in cases:
                env = os.environ.copy()
                env.update(
                    RXGRAPH_MEMORY_LIBRARY=case,
                    RXGRAPH_MEMORY_OPERATION=operation,
                    RXGRAPH_PETGRAPH_NODES=str(n),
                )
                command = (
                    [args.igraph_bin, str(n), operation]
                    if case == "igraph"
                    else [args.rxgraph_bin]
                )
                with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
                    process = subprocess.Popen(command, stdout=out, stderr=err, env=env)
                    _, status, usage = os.wait4(process.pid, 0)
                    process.returncode = os.waitstatus_to_exitcode(status)
                    out.seek(0)
                    err.seek(0)
                    if process.returncode:
                        raise RuntimeError(f"{command} failed: {err.read().decode()}")
                    row = json.loads(out.read())
                    if row["result_count"] != n:
                        raise RuntimeError(f"unexpected result count: {row}")
                    row.update(
                        repeat=repeat,
                        peak_rss_bytes=usage.ru_maxrss
                        * (1 if sys.platform == "darwin" else 1024),
                    )
                    rows.append(row)
                    print(n, repeat, operation, case, flush=True, file=sys.stderr)

print("nodes,operation,library,median_ms,peak_rss_mb")
for n in args.nodes:
    for operation in ("build", "search"):
        for case in ("rxgraph", "petgraph", "igraph"):
            samples = [
                row
                for row in rows
                if row["nodes"] == n
                and row["operation"] == operation
                and row["library"] == case
            ]
            latency = (
                statistics.median(row[f"{operation}_seconds"] for row in samples) * 1000
            )
            rss = (
                statistics.median(row["peak_rss_bytes"] for row in samples) / 1_000_000
            )
            print(f"{n},{operation},{case},{latency:.2f},{rss:.1f}")
