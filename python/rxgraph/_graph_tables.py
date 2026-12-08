from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import polars as pl

ID_COL = "id"
SRC_COL = "src"
DEST_COL = "dest"
NODE_RESERVED_ATTRS = frozenset({ID_COL})
EDGE_RESERVED_ATTRS = frozenset({ID_COL, SRC_COL, DEST_COL})

NodeInput = Mapping[str, Any]
EdgeInput = tuple[int, int] | tuple[int, int, Mapping[str, Any]]


@dataclass(frozen=True)
class GraphTables:
    nodes: pl.DataFrame
    edges: pl.DataFrame


def normalize_table(value: Any) -> Any:
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError(
                "rxgraph expects one node DataFrame and one edge DataFrame"
            )
        return value[0][1]
    return value


def build_bidirectional_edges(edges: Any) -> pl.DataFrame:
    edge_table = normalize_table(edges)
    if not isinstance(edge_table, pl.DataFrame):
        edge_table = pl.DataFrame(edge_table)
    count = edge_table.height
    reverse = edge_table.with_columns(
        pl.Series(ID_COL, range(count, count * 2), dtype=pl.UInt64),
        pl.col(DEST_COL).alias(SRC_COL),
        pl.col(SRC_COL).alias(DEST_COL),
    )
    return pl.concat([edge_table, reverse], how="vertical")


class _LocalTableBuilder:
    def __init__(self, *, bidirectional: bool) -> None:
        self.node_attrs: list[dict[str, Any] | None] = []
        self.edge_srcs: list[int] = []
        self.edge_dests: list[int] = []
        self.edge_attrs: list[dict[str, Any] | None] = []
        self.edge_pairs: list[int] | None = [] if bidirectional else None
        self.next_pair = 0
        self.node_schema: dict[str, pl.DataType] = {}
        self.edge_schema: dict[str, pl.DataType] = {}

    def add_node(self, attrs: Mapping[str, Any] | None = None) -> int:
        node = len(self.node_attrs)
        self.node_attrs.append(_attrs(attrs or {}, "node") or None)
        return node

    def add_edge(
        self, src: int, dest: int, attrs: dict[str, Any] | None, pair: int
    ) -> None:
        self.edge_srcs.append(src)
        self.edge_dests.append(dest)
        self.edge_attrs.append(attrs)
        if self.edge_pairs is not None:
            self.edge_pairs.append(pair)

    def build(self) -> GraphTables:
        node_data = _rows_to_columns(self.node_attrs)
        node_overrides = {ID_COL: pl.UInt64}
        for name, dtype in self.node_schema.items():
            if name not in node_data:
                node_data[name] = [None] * len(self.node_attrs)
                node_overrides[name] = dtype
        node_data[ID_COL] = range(len(self.node_attrs))
        edge_data = _rows_to_columns(self.edge_attrs)
        edge_overrides = {ID_COL: pl.UInt64, SRC_COL: pl.UInt64, DEST_COL: pl.UInt64}
        for name, dtype in self.edge_schema.items():
            if name not in edge_data:
                edge_data[name] = [None] * len(self.edge_attrs)
                edge_overrides[name] = dtype
        edge_data[ID_COL] = range(len(self.edge_srcs))
        edge_data[SRC_COL] = self.edge_srcs
        edge_data[DEST_COL] = self.edge_dests
        nodes = pl.DataFrame(node_data, schema_overrides=node_overrides)
        edges = pl.DataFrame(edge_data, schema_overrides=edge_overrides)
        self.node_schema = {
            name: dtype for name, dtype in nodes.schema.items() if name != ID_COL
        }
        self.edge_schema = {
            name: dtype
            for name, dtype in edges.schema.items()
            if name not in (ID_COL, SRC_COL, DEST_COL)
        }
        return GraphTables(nodes, edges)


def _parse_edge(edge: EdgeInput) -> tuple[int, int, Mapping[str, Any] | None]:
    if len(edge) == 2:
        return edge[0], edge[1], None
    attrs = cast(tuple[int, int, Any], edge)[2]
    if isinstance(attrs, Mapping):
        return edge[0], edge[1], cast(Mapping[str, Any], attrs)
    raise ValueError("edges must be (src, dest) or (src, dest, attrs) tuples")


def _attrs(attrs: Mapping[str, Any], kind: str) -> dict[str, Any]:
    reserved = NODE_RESERVED_ATTRS if kind == "node" else EDGE_RESERVED_ATTRS
    overlap = reserved.intersection(attrs)
    if overlap:
        names = ", ".join(sorted(overlap))
        raise ValueError(f"{kind} attributes cannot use reserved keys: {names}")
    return dict(attrs)


def _rows_to_columns(rows: list[dict[str, Any] | None]) -> dict[str, list[Any]]:
    keys = sorted(
        {
            key
            for row in rows
            if row is not None
            for key, value in row.items()
            if value is not None
        }
    )
    return {
        key: [row.get(key) if row is not None else None for row in rows] for key in keys
    }
