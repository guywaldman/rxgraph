"""Build and compare Rust graph libraries in fresh processes (macOS/Linux)."""

import argparse
import csv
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
OPERATIONS = ("build", "bfs", "dfs", "shortest")


def build(command: list[str], target: str) -> str:
    process = subprocess.run(
        ["cargo", "build", "--release", "--locked", "--message-format=json", *command],
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    for line in process.stdout.splitlines():
        event = json.loads(line)
        if (
            event.get("reason") == "compiler-artifact"
            and event["target"]["name"] == target
            and event.get("executable")
        ):
            return event["executable"]
    raise RuntimeError(f"Cargo did not report the {target} executable")


def sample(executable: str, library: str, operation: str, n: int, shape: str) -> dict:
    env = os.environ.copy()
    env.update(
        RXGRAPH_MEMORY_LIBRARY=library,
        RXGRAPH_MEMORY_OPERATION=operation,
        RXGRAPH_PETGRAPH_NODES=str(n),
        RXGRAPH_BENCH_SHAPE=shape,
        RAYON_NUM_THREADS="1",
    )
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
            raise RuntimeError(
                f"{library} {operation} ({n:,} nodes) failed "
                f"with status {process.returncode}: {err.read().decode()}"
            )
        row = json.loads(out.read())
        if (row["library"], row["operation"], row["nodes"], row["shape"]) != (
            library,
            operation,
            n,
            shape,
        ):
            raise RuntimeError(f"unexpected benchmark result: {row}")
        if operation != "shortest" and row["result_count"] != n:
            raise RuntimeError(f"unexpected result count: {row}")
        row["peak_rss_bytes"] = usage.ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
        return row


def summarize(
    rows: list[dict], nodes: list[int], operations: tuple[str, ...]
) -> list[dict]:
    summary = []
    for n in nodes:
        for operation in operations:
            result = {"nodes": n, "operation": operation}
            for library in LIBRARIES:
                samples = [
                    row
                    for row in rows
                    if row["nodes"] == n
                    and row["operation"] == operation
                    and row["library"] == library
                ]
                field = "build_seconds" if operation == "build" else "search_seconds"
                result[f"{library}_ms"] = (
                    statistics.median(row[field] for row in samples) * 1000
                )
                result[f"{library}_mb"] = (
                    statistics.median(row["peak_rss_bytes"] for row in samples)
                    / 1_000_000
                )
            summary.append(result)
    return summary


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > 0 else None


def format_ms(value: float, *, grouped: bool = False) -> str:
    precision = 4 if value < 0.1 else 2
    return format(value, f",.{precision}f" if grouped else f".{precision}f")


def format_mb(value: float, *, grouped: bool = False) -> str:
    precision = 2 if value < 100 else 1
    return format(value, f",.{precision}f" if grouped else f".{precision}f")


def render_svg(rows: list[dict], shape: str, runs: int) -> str:
    """Render the comparison without optional plotting dependencies."""
    left = 28
    widths = (178, 122, 122, 112, 122, 122, 134)
    positions = [left]
    for width in widths:
        positions.append(positions[-1] + width)
    width = positions[-1] + left
    top, row_height = 146, 39
    height = top + len(rows) * row_height + 77
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        '<title id="title">rxgraph and Petgraph topology benchmarks</title>',
        '<desc id="description">Lower latency and peak memory cells are highlighted. '
        "Ratios are Petgraph divided by rxgraph; values above one favor rxgraph.</desc>",
        "<style>text{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif}"
        ".num{font-variant-numeric:tabular-nums}</style>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#f6f9fc"/>',
        f'<text x="{left}" y="40" fill="#172b3d" font-size="23" font-weight="700">Topology benchmarks</text>',
        f'<text x="{left}" y="66" fill="#52697b" font-size="13">'
        f"{escape(shape.upper())} &#183; MEDIAN OF {runs} RUNS &#183; PETGRAPH / RXGRAPH</text>",
        f'<rect x="{left}" y="88" width="{positions[-1] - left}" height="58" rx="8" fill="#20384b"/>',
    ]
    headers = (
        "CASE",
        "RXGRAPH ms",
        "PETGRAPH ms",
        "SPEEDUP",
        "RXGRAPH MB",
        "PETGRAPH MB",
        "MEMORY RATIO",
    )
    for i, title in enumerate(headers):
        x = positions[i] + 14 if i == 0 else positions[i + 1] - 12
        anchor = "start" if i == 0 else "end"
        parts.append(
            f'<text x="{x}" y="123" text-anchor="{anchor}" fill="#edf5fb" font-size="11.5" font-weight="700">{title}</text>'
        )
    labels = {"build": "Build", "bfs": "BFS", "dfs": "DFS", "shortest": "Shortest path"}
    for index, row in enumerate(rows):
        y = top + index * row_height
        base = "#ffffff" if index % 2 == 0 else "#f1f5f9"
        parts.append(
            f'<rect x="{left}" y="{y}" width="{positions[-1] - left}" height="{row_height}" fill="{base}"/>'
        )
        if index and rows[index - 1]["nodes"] != row["nodes"]:
            parts.append(
                f'<line x1="{left}" y1="{y}" x2="{positions[-1]}" y2="{y}" stroke="#c3d1dd" stroke-width="1.5"/>'
            )
        for first, second in ((1, 2), (4, 5)):
            values = (
                (row["rxgraph_ms"], row["petgraph_ms"])
                if first == 1
                else (row["rxgraph_mb"], row["petgraph_mb"])
            )
            minimum = min(values)
            for col, value in zip((first, second), values):
                if value == minimum:
                    parts.append(
                        f'<rect x="{positions[col] + 3}" y="{y + 3}" width="{widths[col] - 6}" height="{row_height - 6}" rx="5" fill="#d9f3e3"/>'
                    )
        n = row["nodes"]
        scale = (
            f"{n // 1_000_000}M" if n >= 1_000_000 and n % 1_000_000 == 0 else f"{n:,}"
        )
        case = f"{scale} · {labels[row['operation']]}"
        parts.append(
            f'<text x="{left + 14}" y="{y + 25}" fill="#20384b" font-size="13" font-weight="600">{escape(case)}</text>'
        )
        speed = ratio(row["petgraph_ms"], row["rxgraph_ms"])
        memory = ratio(row["petgraph_mb"], row["rxgraph_mb"])
        values = (
            format_ms(row["rxgraph_ms"], grouped=True),
            format_ms(row["petgraph_ms"], grouped=True),
            f"{speed:.2f}×" if speed is not None else "—",
            format_mb(row["rxgraph_mb"], grouped=True),
            format_mb(row["petgraph_mb"], grouped=True),
            f"{memory:.2f}×" if memory is not None else "—",
        )
        for col, value in enumerate(values, start=1):
            color = "#20384b"
            if col in (3, 6):
                comparison = speed if col == 3 else memory
                color = (
                    "#176742"
                    if comparison is not None and comparison >= 1
                    else "#ae5130"
                )
            parts.append(
                f'<text class="num" x="{positions[col + 1] - 12}" y="{y + 25}" text-anchor="end" fill="{color}" font-size="13" font-weight="{700 if col in (3, 6) else 500}">{escape(value)}</text>'
            )
    bottom = top + len(rows) * row_height
    parts.append(
        f'<text x="{left}" y="{bottom + 29}" fill="#52697b" font-size="12">Green cells: lower value. Ratios above 1× favor rxgraph.</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, nargs="+", default=[1_000_000])
    parser.add_argument("--shape", choices=("branching", "chain"), default="branching")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--svg", type=Path, help="write a highlighted SVG table")
    parser.add_argument(
        "--operations", nargs="+", choices=OPERATIONS, default=OPERATIONS
    )
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("peak RSS measurement requires macOS or Linux")
    if args.runs < 1 or any(n < 2 for n in args.nodes):
        parser.error("runs must be positive and node counts must be at least 2")
    if len(set(args.nodes)) != len(args.nodes) or len(set(args.operations)) != len(
        args.operations
    ):
        parser.error("node counts and operations must not be repeated")

    executable = build(
        ["-p", "rxgraph", "--bench", "petgraph_memory"], "petgraph_memory"
    )
    bins = {name: executable for name in LIBRARIES}

    rows = []
    for n in args.nodes:
        for repeat in range(args.runs):
            cases = list(LIBRARIES)
            random.Random(7 + repeat).shuffle(cases)
            for operation in args.operations:
                for library in cases:
                    row = sample(bins[library], library, operation, n, args.shape)
                    rows.append(row)
                    print(
                        f"{n:,} nodes {operation} {library} run {repeat + 1}/{args.runs}: "
                        f"{row['build_seconds' if operation == 'build' else 'search_seconds'] * 1000:.2f} ms, "
                        f"{row['peak_rss_bytes'] / 1_000_000:.1f} MB",
                        file=sys.stderr,
                        flush=True,
                    )
        paths = {
            row["result_count"]
            for row in rows
            if row["nodes"] == n and row["operation"] == "shortest"
        }
        if len(paths) > 1:
            raise RuntimeError(f"shortest-path lengths differ for {n:,} nodes: {paths}")

    summary = summarize(rows, args.nodes, args.operations)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "nodes",
            "operation",
            "rxgraph_ms",
            "petgraph_ms",
            "speedup_x",
            "rxgraph_mb",
            "petgraph_mb",
            "memory_ratio_x",
        )
    )
    for row in summary:
        speed = ratio(row["petgraph_ms"], row["rxgraph_ms"])
        memory = ratio(row["petgraph_mb"], row["rxgraph_mb"])
        writer.writerow(
            (
                row["nodes"],
                row["operation"],
                format_ms(row["rxgraph_ms"]),
                format_ms(row["petgraph_ms"]),
                f"{speed:.2f}" if speed is not None else "",
                format_mb(row["rxgraph_mb"]),
                format_mb(row["petgraph_mb"]),
                f"{memory:.2f}" if memory is not None else "",
            )
        )
    if args.svg:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        args.svg.write_text(
            render_svg(summary, args.shape, args.runs), encoding="utf-8"
        )
        print(f"wrote {args.svg}", file=sys.stderr)


if __name__ == "__main__":
    main()
