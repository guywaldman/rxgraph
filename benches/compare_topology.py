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


def sample(
    executable: str, library: str, operation: str, n: int, shape: str, threads: int
) -> dict:
    env = os.environ.copy()
    env.update(
        RXGRAPH_MEMORY_LIBRARY=library,
        RXGRAPH_MEMORY_OPERATION=operation,
        RXGRAPH_PETGRAPH_NODES=str(n),
        RXGRAPH_BENCH_SHAPE=shape,
        RXGRAPH_BENCH_THREADS=str(threads),
        RAYON_NUM_THREADS=str(threads),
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


def format_memory(value: float) -> str:
    if value >= 1_000:
        return f"{value / 1_000:.1f} GB"
    return f"{format_mb(value)} MB"


def format_latency(value: float) -> str:
    if value >= 1_000:
        return f"{value / 1_000:.1f}s"
    if value >= 100:
        return f"{value:.0f}ms"
    if value >= 1:
        return f"{value:.1f}ms"
    return f"{format_ms(value)}ms"


def render_svg(rows: list[dict]) -> str:
    """Render search and build tables without optional plotting dependencies."""
    search_rows = [row for row in rows if row["operation"] != "build"]
    build_rows = [row for row in rows if row["operation"] == "build"]
    tables = [
        (label, data)
        for label, data in (("Search", search_rows), ("Build", build_rows))
        if data
    ]
    labels = {"bfs": "BFS", "dfs": "DFS", "shortest": "Shortest path"}

    def case_name(row: dict) -> str:
        n = row["nodes"]
        scale = (
            f"{n // 1_000_000}M" if n >= 1_000_000 and n % 1_000_000 == 0 else f"{n:,}"
        )
        return (
            scale
            if row["operation"] == "build"
            else f"{scale} {labels[row['operation']]}"
        )

    case_width = max(230, *(len(case_name(row)) * 13 + 24 for row in rows))
    widths = (case_width, 140, 140, 130, 170, 170, 150)
    table_width = sum(widths)
    gap = 32
    width = table_width * len(tables) + gap * (len(tables) - 1)
    header_height, row_height = 62, 50
    height = header_height + max(len(data) for _, data in tables) * row_height
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        '<title id="title">rxgraph and petgraph topology benchmarks</title>',
        '<desc id="description">Lower latency and peak memory cells are highlighted. '
        "Ratios are petgraph divided by rxgraph; values above one favor rxgraph.</desc>",
        "<style>text{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;"
        "font-size:20px;fill:#222;font-variant-numeric:tabular-nums}</style>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
    ]
    for table_index, (label, table_rows) in enumerate(tables):
        left = table_index * (table_width + gap)
        positions = [left]
        for column_width in widths:
            positions.append(positions[-1] + column_width)
        parts.append(
            f'<rect x="{left}" width="{table_width}" height="{header_height}" fill="#f2f2f2"/>'
        )
        headers = (
            label,
            "rxgraph",
            "petgraph",
            "Speedup",
            "rxgraph max RSS",
            "petgraph max RSS",
            "Memory ratio",
        )
        for i, title in enumerate(headers):
            x = positions[i] + 12 if i == 0 else positions[i + 1] - 12
            anchor = "start" if i == 0 else "end"
            if title in ("rxgraph max RSS", "petgraph max RSS"):
                library = title.removesuffix(" max RSS")
                parts.append(
                    f'<text x="{x}" y="25" text-anchor="{anchor}" font-weight="600">{library}</text>'
                )
                parts.append(
                    f'<text x="{x}" y="50" text-anchor="{anchor}" font-weight="600">max RSS</text>'
                )
            else:
                parts.append(
                    f'<text x="{x}" y="38" text-anchor="{anchor}" font-weight="600">{title}</text>'
                )
        for index, row in enumerate(table_rows):
            y = header_height + index * row_height
            for first, second in ((1, 2), (4, 5)):
                values = (
                    (row["rxgraph_ms"], row["petgraph_ms"])
                    if first == 1
                    else (row["rxgraph_mb"], row["petgraph_mb"])
                )
                for col, value in zip((first, second), values):
                    if value == min(values):
                        parts.append(
                            f'<rect x="{positions[col]}" y="{y}" width="{widths[col]}" height="{row_height}" fill="#e4f2e7"/>'
                        )
            case = case_name(row)
            parts.append(f'<text x="{left + 12}" y="{y + 32}">{escape(case)}</text>')
            speed = ratio(row["petgraph_ms"], row["rxgraph_ms"])
            memory = ratio(row["petgraph_mb"], row["rxgraph_mb"])
            values = (
                format_latency(row["rxgraph_ms"]),
                format_latency(row["petgraph_ms"]),
                f"{speed:.2f}×" if speed is not None else "—",
                format_memory(row["rxgraph_mb"]),
                format_memory(row["petgraph_mb"]),
                f"{memory:.2f}×" if memory is not None else "—",
            )
            for col, value in enumerate(values, start=1):
                parts.append(
                    f'<text x="{positions[col + 1] - 12}" y="{y + 32}" text-anchor="end">{escape(value)}</text>'
                )
        bottom = header_height + len(table_rows) * row_height
        for y in [
            0,
            header_height,
            *(header_height + i * row_height for i in range(1, len(table_rows) + 1)),
        ]:
            parts.append(
                f'<line x1="{left}" y1="{y}" x2="{left + table_width}" y2="{y}" stroke="#ddd"/>'
            )
        for x in positions:
            parts.append(
                f'<line x1="{x}" y1="0" x2="{x}" y2="{bottom}" stroke="#ddd"/>'
            )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, nargs="+", default=[1_000_000])
    parser.add_argument("--shape", choices=("branching", "chain"), default="branching")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--threads", type=int, default=1, help="concurrent searches per graph"
    )
    parser.add_argument("--svg", type=Path, help="write a highlighted SVG table")
    parser.add_argument("--operations", nargs="+", choices=OPERATIONS)
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("peak RSS measurement requires macOS or Linux")
    if args.runs < 1 or args.threads < 1 or any(n < 2 for n in args.nodes):
        parser.error(
            "runs and threads must be positive and node counts must be at least 2"
        )
    if args.operations is None:
        args.operations = OPERATIONS if args.threads == 1 else OPERATIONS[1:]
    if args.threads > 1 and "build" in args.operations:
        parser.error("concurrent searches do not benchmark graph construction")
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
                    row = sample(
                        bins[library], library, operation, n, args.shape, args.threads
                    )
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
            "rxgraph_max_rss_mb",
            "petgraph_max_rss_mb",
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
        args.svg.write_text(render_svg(summary), encoding="utf-8")
        print(f"wrote {args.svg}", file=sys.stderr)


if __name__ == "__main__":
    main()
