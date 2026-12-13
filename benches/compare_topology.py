"""Compare graph workloads in fresh processes (macOS/Linux)."""

import argparse
import csv
import itertools
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = ("rxgraph", "petgraph")
SHAPES = ("chain", "branching", "cyclic", "hub", "disconnected")
ORDERS = ("sorted", "shuffled")
OPERATIONS = ("build", "bfs", "dfs", "shortest", "stateful", "stateful_dfs")


def build() -> str:
    process = subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--message-format=json",
            "-p",
            "rxgraph",
            "--features",
            "algorithms",
            "--bench",
            "petgraph_memory",
        ],
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    for line in process.stdout.splitlines():
        event = json.loads(line)
        if (
            event.get("reason") == "compiler-artifact"
            and event["target"]["name"] == "petgraph_memory"
            and event.get("executable")
        ):
            return event["executable"]
    raise RuntimeError("Cargo did not report the benchmark executable")


def sample(
    executable: str,
    library: str,
    case: tuple,
    threads: int,
    incoming: bool,
    full_check: bool,
    seed: int,
) -> dict:
    n, shape, order, operation = case
    env = os.environ.copy()
    env.update(
        RXGRAPH_MEMORY_LIBRARY=library,
        RXGRAPH_MEMORY_OPERATION=operation,
        RXGRAPH_PETGRAPH_NODES=str(n),
        RXGRAPH_BENCH_SHAPE=shape,
        RXGRAPH_BENCH_ORDER=order,
        RXGRAPH_BENCH_SEED=str(seed),
        RXGRAPH_BENCH_THREADS=str(threads),
        RXGRAPH_BENCH_INCOMING="1" if incoming else "0",
        RAYON_NUM_THREADS=str(threads),
    )
    if full_check:
        env["RXGRAPH_BENCH_FULL_CHECK"] = "1"
    else:
        env.pop("RXGRAPH_BENCH_FULL_CHECK", None)
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        process = subprocess.Popen([executable], stdout=out, stderr=err, env=env)
        try:
            _, status, usage = os.wait4(process.pid, 0)
        except BaseException:
            process.terminate()
            process.wait()
            raise
        process.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0)
        err.seek(0)
        if process.returncode:
            raise RuntimeError(f"{library} {case} failed: {err.read().decode()}")
        row = json.load(out)
        if (
            row["library"],
            row["nodes"],
            row["shape"],
            row["order"],
            row["operation"],
            row["incoming"],
            row["seed"],
        ) != (library, n, shape, order, operation, incoming, seed):
            raise RuntimeError(f"unexpected benchmark result: {row}")
        process_peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        if row["peak_rss_bytes"] > process_peak + 1024 * 1024:
            raise RuntimeError(f"RSS accounting mismatch: {row}")
        return row


def summarize(records: list[dict], cases: list[tuple]) -> list[dict]:
    summary = []
    for n, shape, order, operation in cases:
        selected = [
            r
            for r in records
            if (r["nodes"], r["shape"], r["order"], r["operation"])
            == (n, shape, order, operation)
        ]
        for run in {r["run"] for r in selected}:
            pair = [r for r in selected if r["run"] == run]
            if (
                {r["library"] for r in pair} != set(LIBRARIES)
                or len(pair) != 2
                or len(
                    {
                        (r["edges"], r["digest"], r["incoming_digest"], r["seed"])
                        for r in pair
                    }
                )
                != 1
            ):
                raise RuntimeError(
                    f"outputs differ for {(n, shape, order, operation, run)}: {pair}"
                )
        if (
            not selected
            or len({(r["edges"], r["result_count"]) for r in selected}) != 1
        ):
            raise RuntimeError(
                f"inconsistent results for {(n, shape, order, operation)}"
            )
        if (
            order == "sorted"
            and len({(r["digest"], r["incoming_digest"]) for r in selected}) != 1
        ):
            raise RuntimeError(
                f"outputs differ between runs for {(n, shape, order, operation)}"
            )
        row = {
            "nodes": n,
            "shape": shape,
            "order": order,
            "operation": operation,
            "result_count": selected[0]["result_count"],
        }
        for lib in LIBRARIES:
            samples = [r for r in selected if r["library"] == lib]
            field = "build_seconds" if operation == "build" else "search_seconds"
            row[f"{lib}_ms"] = statistics.median(r[field] for r in samples) * 1000
            row[f"{lib}_graph_mb"] = (
                statistics.median(r["graph_rss_delta_bytes"] for r in samples)
                / 1_000_000
            )
            row[f"{lib}_peak_mb"] = (
                statistics.median(r["peak_rss_bytes"] for r in samples) / 1_000_000
            )
            row[f"{lib}_prepare_ms"] = (
                statistics.median(r["prepare_seconds"] for r in samples) * 1000
            )
        summary.append(row)
    return summary


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > 0 else None


def latency(ms: float) -> str:
    if ms >= 1000:
        return f"{ms / 1000:.1f}s"
    if ms >= 100:
        return f"{ms:.0f}ms"
    if ms >= 1:
        return f"{ms:.1f}ms"
    return f"{ms:.4f}ms"


def memory(mb: float) -> str:
    if abs(mb) >= 1000:
        return f"{mb / 1000:.1f} GB"
    if abs(mb) >= 100:
        return f"{mb:.0f} MB"
    return f"{mb:.1f} MB"


def render_svg(rows: list[dict]) -> str:
    labels = {
        "bfs": "BFS",
        "dfs": "DFS",
        "shortest": "Shortest",
        "stateful": "Stateful BFS ×512",
        "stateful_dfs": "Stateful DFS ×512",
    }
    tables = [
        (label, part)
        for label, part in (
            ("Search", [r for r in rows if r["operation"] != "build"]),
            ("Build", [r for r in rows if r["operation"] == "build"]),
        )
        if part
    ]

    def name(row: dict) -> str:
        n = row["nodes"]
        size = (
            f"{n // 1_000_000}M" if n >= 1_000_000 and n % 1_000_000 == 0 else f"{n:,}"
        )
        op = "" if row["operation"] == "build" else " " + labels[row["operation"]]
        return f"{size} {row['shape']} {row['order']}{op}"

    case_width = max(280, *(len(name(r)) * 12 + 24 for r in rows))
    widths = (case_width, 140, 140, 130, 150, 150, 150, 150, 140)
    table_width = sum(widths)
    gap = 32
    width = table_width * len(tables) + gap * (len(tables) - 1)
    header, row_height = 62, 50
    height = header + max(len(part) for _, part in tables) * row_height
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">rxgraph and petgraph benchmarks</title>',
        '<desc id="desc">Lower latency and memory are highlighted; ratios are petgraph divided by rxgraph.</desc>',
        "<style>text{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;font-size:20px;fill:#222;font-variant-numeric:tabular-nums}</style>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
    ]
    for table_idx, (label, part) in enumerate(tables):
        left = table_idx * (table_width + gap)
        pos = [left]
        for w in widths:
            pos.append(pos[-1] + w)
        parts.append(
            f'<rect x="{left}" width="{table_width}" height="{header}" fill="#f2f2f2"/>'
        )
        heads = (
            (label, ""),
            ("rxgraph", ""),
            ("petgraph", ""),
            ("Speedup", ""),
            ("rxgraph", "RSS Δ"),
            ("petgraph", "RSS Δ"),
            ("rxgraph", "max RSS"),
            ("petgraph", "max RSS"),
            ("RSS ratio", ""),
        )
        for col, (first, second) in enumerate(heads):
            x = pos[col] + 12 if col == 0 else pos[col + 1] - 12
            anchor = "start" if col == 0 else "end"
            if second:
                parts.append(
                    f'<text x="{x}" y="25" text-anchor="{anchor}" font-weight="600">{escape(first)}</text>'
                )
                parts.append(
                    f'<text x="{x}" y="50" text-anchor="{anchor}" font-weight="600">{escape(second)}</text>'
                )
            else:
                parts.append(
                    f'<text x="{x}" y="38" text-anchor="{anchor}" font-weight="600">{escape(first)}</text>'
                )
        for i, row in enumerate(part):
            y = header + i * row_height
            if row["operation"].startswith("stateful"):
                parts.append(
                    f'<rect x="{left}" y="{y}" width="{table_width}" height="{row_height}" fill="#f2f2f2"/>'
                )
            for left_col, right_col, field in (
                (1, 2, "ms"),
                (4, 5, "graph_mb"),
                (6, 7, "peak_mb"),
            ):
                vals = (row[f"rxgraph_{field}"], row[f"petgraph_{field}"])
                for col, v in zip((left_col, right_col), vals):
                    if v == min(vals):
                        parts.append(
                            f'<rect x="{pos[col]}" y="{y}" width="{widths[col]}" height="{row_height}" fill="#e4f2e7"/>'
                        )
            speed = ratio(row["petgraph_ms"], row["rxgraph_ms"])
            rss = ratio(row["petgraph_peak_mb"], row["rxgraph_peak_mb"])
            vals = (
                latency(row["rxgraph_ms"]),
                latency(row["petgraph_ms"]),
                f"{speed:.2f}×" if speed is not None else "—",
                memory(row["rxgraph_graph_mb"]),
                memory(row["petgraph_graph_mb"]),
                memory(row["rxgraph_peak_mb"]),
                memory(row["petgraph_peak_mb"]),
                f"{rss:.2f}×" if rss is not None else "—",
            )
            parts.append(
                f'<text x="{left + 12}" y="{y + 32}">{escape(name(row))}</text>'
            )
            for col, value in enumerate(vals, 1):
                parts.append(
                    f'<text x="{pos[col + 1] - 12}" y="{y + 32}" text-anchor="end">{escape(value)}</text>'
                )
        bottom = header + len(part) * row_height
        for y in [
            0,
            header,
            *(header + i * row_height for i in range(1, len(part) + 1)),
        ]:
            parts.append(
                f'<line x1="{left}" y1="{y}" x2="{left + table_width}" y2="{y}" stroke="#ddd"/>'
            )
        for x in pos:
            parts.append(
                f'<line x1="{x}" y1="0" x2="{x}" y2="{bottom}" stroke="#ddd"/>'
            )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, nargs="+", default=[1_000_000])
    parser.add_argument("--shape", nargs="+", choices=SHAPES, default=["branching"])
    parser.add_argument("--order", nargs="+", choices=ORDERS, default=["sorted"])
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument(
        "--seed",
        type=int,
        default=20261208,
        help="first shuffle seed; each run increments it",
    )
    parser.add_argument(
        "--threads", type=int, default=1, help="concurrent searches per graph"
    )
    parser.add_argument(
        "--incoming",
        action="store_true",
        help="prepare incoming traversal for both graphs before measuring graph RSS",
    )
    parser.add_argument(
        "--full-check",
        action="store_true",
        help="also compare every constructed edge with the input",
    )
    parser.add_argument("--operations", nargs="+", choices=OPERATIONS)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("RSS requires macOS or Linux")
    if args.runs < 1 or args.threads < 1 or any(n < 2 for n in args.nodes):
        parser.error("runs and threads must be positive; nodes must be at least 2")
    if args.seed < 0 or args.seed + args.runs - 1 > 2**64 - 1:
        parser.error("seed plus runs must fit an unsigned 64-bit integer")
    if args.operations is None:
        args.operations = list(OPERATIONS if args.threads == 1 else OPERATIONS[1:])
    if args.threads > 1 and "build" in args.operations:
        parser.error("concurrent searches do not benchmark build")
    for items in (args.nodes, args.shape, args.order, args.operations):
        if len(set(items)) != len(items):
            parser.error("repeated inputs are not allowed")
    cases = [
        case
        for case in itertools.product(
            args.nodes, args.shape, args.order, args.operations
        )
        if not case[3].startswith("stateful") or case[1] == "branching"
    ]
    if not cases:
        parser.error("stateful requires the branching shape")
    executable = build()
    records = []
    for repeat in range(args.runs):
        shuffled = list(enumerate(cases))
        random.Random(991 + repeat).shuffle(shuffled)
        for case_index, case in shuffled:
            libraries = LIBRARIES if (case_index + repeat) % 2 == 0 else LIBRARIES[::-1]
            for lib in libraries:
                row = sample(
                    executable,
                    lib,
                    case,
                    args.threads,
                    args.incoming,
                    args.full_check,
                    args.seed + repeat,
                )
                row["run"] = repeat
                records.append(row)
                field = "build_seconds" if case[3] == "build" else "search_seconds"
                print(
                    f"{case} {lib} {repeat + 1}/{args.runs}: {row[field] * 1000:.3f} ms",
                    file=sys.stderr,
                    flush=True,
                )
    rows = summarize(records, cases)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "nodes",
            "shape",
            "order",
            "operation",
            "result_count",
            "rxgraph_ms",
            "petgraph_ms",
            "speedup_x",
            "rxgraph_ready_rss_delta_mb",
            "petgraph_ready_rss_delta_mb",
            "rxgraph_max_rss_mb",
            "petgraph_max_rss_mb",
            "rss_ratio_x",
            "rxgraph_prepare_ms",
            "petgraph_prepare_ms",
        )
    )
    for r in rows:
        speed = ratio(r["petgraph_ms"], r["rxgraph_ms"])
        rss = ratio(r["petgraph_peak_mb"], r["rxgraph_peak_mb"])
        writer.writerow(
            (
                r["nodes"],
                r["shape"],
                r["order"],
                r["operation"],
                r["result_count"],
                f"{r['rxgraph_ms']:.6f}",
                f"{r['petgraph_ms']:.6f}",
                f"{speed:.2f}" if speed is not None else "",
                f"{r['rxgraph_graph_mb']:.2f}",
                f"{r['petgraph_graph_mb']:.2f}",
                f"{r['rxgraph_peak_mb']:.2f}",
                f"{r['petgraph_peak_mb']:.2f}",
                f"{rss:.2f}" if rss is not None else "",
                f"{r['rxgraph_prepare_ms']:.6f}",
                f"{r['petgraph_prepare_ms']:.6f}",
            )
        )
    if args.svg:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        args.svg.write_text(render_svg(rows), encoding="utf-8")
        print(f"wrote {args.svg}", file=sys.stderr)


if __name__ == "__main__":
    main()
