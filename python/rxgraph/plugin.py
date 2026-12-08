from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from os import PathLike, fspath
from typing import Any, Self

import polars as pl

from ._graph_tables import (
    DEST_COL,
    ID_COL,
    SRC_COL,
    EdgeInput,
    NodeInput,
    _LocalTableBuilder,
    _attrs,
    _parse_edge,
    build_bidirectional_edges,
    normalize_table,
)


def _collect_stable(frame: pl.LazyFrame) -> pl.DataFrame:
    # Topology and payloads are collected separately and aligned by row position.
    # Polars 2's default streaming engine can reorder otherwise identical queries.
    return frame.collect(engine="in-memory")


def _payload_frame(batch: Any) -> pl.DataFrame:
    result = pl.from_arrow(batch)
    # Polars 2 imports an Arrow record batch as a struct Series.
    return result.struct.unnest() if isinstance(result, pl.Series) else result


def export_api(namespace: dict[str, Any], native_module: Any) -> None:
    """Export the Python API bound to ``native_module`` into ``namespace``."""
    _rxgraph = native_module
    module_name = namespace.get("__name__", __name__)

    TYPE_COL = "type"

    SearchStats = _rxgraph.SearchStats
    rayon_thread_count = _rxgraph.rayon_thread_count

    @dataclass
    class Node:
        id: int
        payload: dict[str, Any]

    @dataclass
    class Edge:
        id: int
        source: int
        destination: int
        payload: dict[str, Any]

    class Graph:
        """Arrow-backed directed graph."""

        def __init__(
            self,
            nodes: Any = None,
            edges: Any = None,
            *,
            _bidirectional: bool = False,
        ) -> None:
            if (nodes is None) != (edges is None):
                raise TypeError("nodes and edges must both be provided")
            self._bidirectional = _bidirectional
            self._builder: _LocalTableBuilder | None = None
            self._builder_dirty = False
            if nodes is None:
                self._builder = _LocalTableBuilder(bidirectional=_bidirectional)
                self._builder_dirty = True
                self._native_graph = None
            else:
                self._native_graph = _rxgraph.Graph(
                    normalize_table(nodes), normalize_table(edges)
                )
            # Lazy payload sources. Set only by ``from_lazy``. ``None`` for eager graphs.
            self._lazy_nodes: pl.LazyFrame | None = None
            self._lazy_edges: pl.LazyFrame | None = None
            self._parquet_paths: tuple[str, str] | None = None
            # Payload columns currently installed in the native graph (avoids re-projecting
            # the same columns across repeated searches).
            self._loaded_node_cols: frozenset[str] | None = None
            self._loaded_edge_cols: frozenset[str] | None = None

        @property
        def _inner(self):
            if self._builder_dirty:
                assert self._builder is not None
                tables = self._builder.build()
                native_graph = _rxgraph.Graph(tables.nodes, tables.edges)
                self._native_graph = native_graph
                self._builder_dirty = False
            return self._native_graph

        @_inner.setter
        def _inner(self, value):
            self._native_graph = value

        def _mutable_builder(self) -> _LocalTableBuilder:
            if self._builder is None:
                raise TypeError(
                    "graph mutation requires a graph created with Graph() or BidirectionalGraph()"
                )
            return self._builder

        def add_node(self, **attrs: Any) -> int:
            """Add a node and return its graph-local ID."""
            builder = self._mutable_builder()
            node = builder.add_node(attrs)
            self._builder_dirty = True
            return node

        def update_node(self, node: int, **attrs: Any) -> None:
            """Update the attributes of an existing node."""
            builder = self._mutable_builder()
            if (
                isinstance(node, bool)
                or not isinstance(node, int)
                or not 0 <= node < len(builder.node_attrs)
            ):
                raise ValueError(f"node id {node!r} is not present in the graph")
            changes = _attrs(attrs, "node")
            existing = builder.node_attrs[node]
            if existing is None:
                builder.node_attrs[node] = changes or None
            else:
                existing.update(changes)
            self._builder_dirty = True

        def add_nodes_from(self, nodes: Iterable[Mapping[str, Any]]) -> None:
            """Add node payloads in order."""
            rows = [_attrs(attrs, "node") or None for attrs in nodes]
            builder = self._mutable_builder()
            builder.node_attrs.extend(rows)
            self._builder_dirty |= bool(rows)

        def add_edge(self, src: int, dest: int, **attrs: Any) -> int:
            """Add an edge and return its graph-local ID."""
            edge = len(self._mutable_builder().edge_srcs)
            self.add_edges_from([(src, dest, attrs)])
            return edge

        def add_edges_from(self, edges: Iterable[EdgeInput]) -> None:
            """Add edges between existing graph-local node IDs."""
            builder = self._mutable_builder()
            parsed = []
            for edge in edges:
                if len(edge) not in (2, 3):
                    raise ValueError(
                        "edges must be (src, dest) or (src, dest, attrs) tuples"
                    )
                src, dest, attrs = _parse_edge(edge)
                for node in (src, dest):
                    if (
                        isinstance(node, bool)
                        or not isinstance(node, int)
                        or not 0 <= node < len(builder.node_attrs)
                    ):
                        raise ValueError(
                            f"node id {node!r} is not present in the graph"
                        )
                parsed.append((src, dest, _attrs(attrs or {}, "edge") or None))
            for src, dest, attrs in parsed:
                pair = builder.next_pair
                builder.next_pair += 1
                builder.add_edge(src, dest, attrs, pair)
                if self._bidirectional:
                    builder.add_edge(dest, src, attrs, pair)
            self._builder_dirty |= bool(parsed)

        def remove_node(self, node: int) -> None:
            """Remove a node and incident edges; later IDs shift down."""
            builder = self._mutable_builder()
            if (
                isinstance(node, bool)
                or not isinstance(node, int)
                or not 0 <= node < len(builder.node_attrs)
            ):
                raise ValueError(f"node id {node!r} is not present in the graph")
            keep = [
                i
                for i, (src, dest) in enumerate(
                    zip(builder.edge_srcs, builder.edge_dests)
                )
                if src != node and dest != node
            ]
            self._retain_edges(keep)
            builder.node_attrs.pop(node)
            builder.edge_srcs = [src - (src > node) for src in builder.edge_srcs]
            builder.edge_dests = [dest - (dest > node) for dest in builder.edge_dests]
            self._builder_dirty = True

        def remove_edge(self, edge: int) -> None:
            """Remove an edge by ID; later edge IDs shift down."""
            builder = self._mutable_builder()
            if (
                isinstance(edge, bool)
                or not isinstance(edge, int)
                or not 0 <= edge < len(builder.edge_srcs)
            ):
                raise ValueError(f"unknown edge {edge!r}")
            if builder.edge_pairs is None:
                keep = [i for i in range(len(builder.edge_srcs)) if i != edge]
            else:
                pair = builder.edge_pairs[edge]
                keep = [
                    i for i, value in enumerate(builder.edge_pairs) if value != pair
                ]
            self._retain_edges(keep)
            self._builder_dirty = True

        def _retain_edges(self, indices: list[int]) -> None:
            builder = self._mutable_builder()
            builder.edge_srcs = [builder.edge_srcs[i] for i in indices]
            builder.edge_dests = [builder.edge_dests[i] for i in indices]
            builder.edge_attrs = [builder.edge_attrs[i] for i in indices]
            if builder.edge_pairs is not None:
                builder.edge_pairs = [builder.edge_pairs[i] for i in indices]

        @classmethod
        def from_edges(
            cls,
            edges: Iterable[EdgeInput],
            *,
            nodes: Iterable[NodeInput] | None = None,
        ) -> Self:
            graph = cls()
            edges = list(edges)
            if type(graph) not in (Graph, BidirectionalGraph):
                if nodes is not None:
                    graph.add_nodes_from(nodes)
                elif edges:
                    endpoints = [node for edge in edges for node in edge[:2]]
                    if any(
                        isinstance(node, bool) or not isinstance(node, int) or node < 0
                        for node in endpoints
                    ):
                        raise ValueError(
                            "edge endpoints must be non-negative graph-local IDs"
                        )
                    graph.add_nodes_from({} for _ in range(max(endpoints) + 1))
                graph.add_edges_from(edges)
                return graph
            builder = graph._mutable_builder()
            if nodes is not None:
                graph.add_nodes_from(nodes)
            if builder.edge_pairs is None:
                split = getattr(_rxgraph, "_split_topology_edges", None)
                count = len(builder.node_attrs) if nodes is not None else None
                result = split(edges, _attrs, count) if split is not None else None
                if result is not None:
                    builder.edge_srcs, builder.edge_dests, payloads, highest = result
                    builder.edge_attrs = payloads or [None] * len(builder.edge_srcs)
                    builder.next_pair = len(builder.edge_srcs)
                    if nodes is None:
                        builder.node_attrs = [None] * (
                            highest + 1 if highest is not None else 0
                        )
                    return graph
            highest = -1
            node_count = None if nodes is None else len(builder.node_attrs)
            sources = builder.edge_srcs
            destinations = builder.edge_dests
            payloads = builder.edge_attrs
            pairs = builder.edge_pairs
            for edge in edges:
                size = len(edge)
                if size == 2:
                    src, dest = edge
                    attrs = None
                elif size == 3:
                    src, dest, attrs = _parse_edge(edge)
                else:
                    raise ValueError(
                        "edges must be (src, dest) or (src, dest, attrs) tuples"
                    )
                for node in (src, dest):
                    if (
                        type(node) is not int
                        and (isinstance(node, bool) or not isinstance(node, int))
                    ) or node < 0:
                        if node_count is None:
                            raise ValueError(
                                "edge endpoints must be non-negative graph-local IDs"
                            )
                        raise ValueError(
                            f"node id {node!r} is not present in the graph"
                        )
                    if node_count is not None and node >= node_count:
                        raise ValueError(
                            f"node id {node!r} is not present in the graph"
                        )
                if node_count is None:
                    if src > highest:
                        highest = src
                    if dest > highest:
                        highest = dest
                payload = (_attrs(attrs, "edge") or None) if attrs else None
                sources.append(src)
                destinations.append(dest)
                payloads.append(payload)
                if pairs is not None:
                    pair = builder.next_pair
                    builder.next_pair += 1
                    pairs.append(pair)
                    sources.append(dest)
                    destinations.append(src)
                    payloads.append(payload)
                    pairs.append(pair)
            if pairs is None:
                builder.next_pair = len(sources)
            if node_count is None:
                builder.node_attrs = [None] * (highest + 1)
            return graph

        @classmethod
        def from_lazy(
            cls,
            nodes: "pl.LazyFrame",
            edges: "pl.LazyFrame",
        ) -> Self:
            """
            Build a graph from Polars ``LazyFrame``s, deferring payload columns.

            Similar to ``Graph(nodes=..., edges=...)`` but for LazyFrames.

            Use this with lazy I/O sources (e.g. ``pl.scan_parquet(...)``) to reduce I/O strain
            and also to cap memory.
            Ideal for scenarios of traversing over a large and complex graph, where the working set/frontier may be
            a lot smaller than the actual node count.

            IMPORTANT: The LazyFrames *must* keep a stable row order across collects (one row per
            node/edge), since payload reads index by row position.
            IDs must match their row positions in both tables.

            :param nodes: Lazy DataFrame for the nodes, with at least an ``id`` column.
            :param edges: Lazy DataFrame for the edges, with at least ``id``, ``src``, and ``dest`` columns.
            """
            node_schema = nodes.collect_schema()
            edge_schema = edges.collect_schema()

            node_topo = [ID_COL] + ([TYPE_COL] if TYPE_COL in node_schema else [])
            edge_topo = [ID_COL, SRC_COL, DEST_COL] + (
                [TYPE_COL] if TYPE_COL in edge_schema else []
            )

            graph = cls.__new__(cls)
            Graph.__init__(
                graph,
                _collect_stable(nodes.select(node_topo)),
                _collect_stable(edges.select(edge_topo)),
            )
            graph._lazy_nodes = nodes
            graph._lazy_edges = edges
            graph._loaded_node_cols = frozenset()
            graph._loaded_edge_cols = frozenset()
            return graph

        @classmethod
        def from_parquet(
            cls,
            nodes: str | PathLike[str],
            edges: str | PathLike[str],
            *,
            payloads: str = "eager",
        ) -> Self:
            """Build a file-backed graph from Parquet node and edge tables.

            Topology is loaded eagerly from ``id`` and ``src_id``/``dest_id``
            (or ``src``/``dest``). Native typed kernels use ``payloads="eager"``
            to decode payload structs before search, or ``payloads="lazy"`` to
            decode only touched payload rows during search.
            """
            graph = cls.__new__(cls)
            graph._builder = None
            graph._builder_dirty = False
            graph._bidirectional = False
            graph._inner = _rxgraph.Graph.from_parquet(
                fspath(nodes),
                fspath(edges),
                payloads,
            )
            graph._lazy_nodes = None
            graph._lazy_edges = None
            graph._parquet_paths = (
                (fspath(nodes), fspath(edges)) if payloads == "lazy" else None
            )
            graph._loaded_node_cols = None
            graph._loaded_edge_cols = None
            return graph

        def nodes(self) -> Iterator[Node]:
            """Iterate over nodes, loading lazy payloads in batches."""
            if self._lazy_nodes is not None or self._parquet_paths is not None:
                source = (
                    self._lazy_nodes
                    if self._lazy_nodes is not None
                    else pl.scan_parquet(self._parquet_paths[0])
                )

                def rows():
                    for batch in source.collect_batches():
                        for row in batch.iter_rows(named=True):
                            node = row.pop(ID_COL)
                            yield Node(node, row)

                return rows()
            inner = self._inner
            payloads = _payload_frame(inner._node_payloads())
            return (
                Node(
                    node,
                    payloads.row(index, named=True) if payloads.width else {},
                )
                for index, node in inner._nodes()
            )

        def edges(
            self,
        ) -> Iterator[Edge]:
            """Iterate over edges.

            Bidirectional graphs expose both traversable directions.
            """
            if self._lazy_edges is not None or self._parquet_paths is not None:
                parquet = self._parquet_paths is not None
                source = (
                    self._lazy_edges
                    if self._lazy_edges is not None
                    else pl.scan_parquet(self._parquet_paths[1])
                )

                def rows():
                    for batch in source.collect_batches():
                        for row in batch.iter_rows(named=True):
                            edge = row.pop(ID_COL)
                            src = row.pop(
                                "src_id" if parquet and "src_id" in row else SRC_COL
                            )
                            dest = row.pop(
                                "dest_id" if parquet and "dest_id" in row else DEST_COL
                            )
                            if parquet:
                                for name in (SRC_COL, "src_id", DEST_COL, "dest_id"):
                                    row.pop(name, None)
                            yield Edge(edge, src, dest, row)

                return rows()
            inner = self._inner
            payloads = _payload_frame(inner._edge_payloads())
            return (
                Edge(
                    edge,
                    src,
                    dest,
                    payloads.row(index, named=True) if payloads.width else {},
                )
                for index, edge, src, dest in inner._edges()
            )

        def __repr__(self) -> str:
            return f"{type(self).__name__}(nodes={self.node_count}, edges={self.edge_count})"

        def to_dot(self) -> str:
            """Return Graphviz DOT with IDs and payloads, loading lazy rows as needed."""

            def label(identifier: int, payload: dict[str, Any]) -> str:
                value = f"{identifier}: {payload}" if payload else str(identifier)
                return (
                    value.replace("\\", "\\\\")
                    .replace('"', '\\"')
                    .replace("\n", "\\n")
                    .replace("\r", "\\r")
                )

            lines = ["digraph {"]
            for node in self.nodes():
                lines.append(
                    f'    n{node.id} [label="{label(node.id, node.payload)}"];'
                )
            for edge in self.edges():
                lines.append(
                    f"    n{edge.source} -> n{edge.destination} "
                    f'[label="{label(edge.id, edge.payload)}"];'
                )
            return "\n".join([*lines, "}", ""])

        @property
        def node_count(self) -> int:
            return self._inner.node_count

        @property
        def edge_count(self) -> int:
            return self._inner.edge_count

        def _node_id(self, node: int) -> int:
            if (
                isinstance(node, bool)
                or not isinstance(node, int)
                or not 0 <= node < self.node_count
            ):
                raise ValueError(f"node id {node!r} is not present in the graph")
            return node

        def search(
            self,
            *,
            start_nodes: Iterable[int],
            kernel: str,
            params: Mapping[str, Any] | None = None,
            columns: Iterable[str] | None = None,
            max_depth: int | None = None,
            max_paths: int | None = None,
            strategy: str = "dfs",
            parallel: bool = True,
            intermediate_states: bool = False,
            progress: bool = False,
            max_visits_per_node: int = 1,
            max_visits_per_cycle: int | None = None,
            optimizations: Mapping[str, Any] | None = None,
            timeout: float | None = None,
        ) -> "SearchResult":
            """Run a stateful traversal using a registered Rust kernel.

            :param kernel: Registered kernel name.
            :param params: Parameters passed to the kernel.
            :param columns: Payload columns to load for a ``from_lazy`` graph.
            :param max_depth: Maximum accepted-edge depth per path.
            :param max_paths: Maximum number of returned paths.
            :param timeout: Time limit in seconds; expiry raises TimeoutError.
            :param strategy: ``"dfs"`` or ``"bfs"``.
            :param parallel: Use parallel traversal when supported.
            :param intermediate_states: Include state history on paths.
            :param progress: Report traversal progress on stderr.
            :param max_visits_per_node: Maximum occurrences of a node per path.
            :param max_visits_per_cycle: Maximum completions of each simple cycle.
            :param optimizations: Target and memoization options for native kernels.
            """
            if not isinstance(kernel, str):
                raise TypeError("search requires a named native kernel")
            kernel_params = dict(params or {})
            self._ensure_payload_columns(columns)
            start_node_ids = [self._node_id(node) for node in start_nodes]

            inner = self._inner.search_kernel(
                kernel,
                kernel_params,
                start_node_ids,
                max_depth,
                max_paths,
                strategy,
                parallel,
                intermediate_states,
                progress,
                max_visits_per_node,
                **_search_kwargs(timeout, optimizations, max_visits_per_cycle),
            )
            return SearchResult._from_inner(inner)

        def search_batches(
            self,
            *,
            start_nodes: Iterable[int],
            kernel: str,
            params: Mapping[str, Any] | None = None,
            columns: Iterable[str] | None = None,
            max_depth: int | None = None,
            max_paths: int | None = None,
            strategy: str = "dfs",
            parallel: bool = True,
            intermediate_states: bool = False,
            progress: bool = False,
            max_visits_per_node: int = 1,
            max_visits_per_cycle: int | None = None,
            batch_size: int = 1024,
            optimizations: Mapping[str, Any] | None = None,
            timeout: float | None = None,
        ) -> "SearchStream":
            """Pull batches from a named native kernel. No work runs between pulls.

            The optional timeout is in seconds from stream creation, including time
            between pulls. Expiry raises TimeoutError and closes the stream.

            Batches contain at most ``batch_size`` paths. Use a context manager
            or ``close()`` to release an unfinished search. Eager typed kernels honor
            ``parallel``. Lazy Parquet
            stores use serial traversal.
            ``optimizations`` has the same graph-native options as :meth:`search`.
            """
            if (
                not isinstance(batch_size, int)
                or isinstance(batch_size, bool)
                or batch_size <= 0
            ):
                raise ValueError("batch_size must be a positive integer")
            if not isinstance(kernel, str):
                raise TypeError("search_batches requires a named native kernel")
            kernel_params = dict(params or {})
            self._ensure_payload_columns(columns)
            inner = self._inner.search_kernel_batches(
                kernel,
                kernel_params,
                [self._node_id(node) for node in start_nodes],
                max_depth,
                max_paths,
                strategy,
                parallel,
                intermediate_states,
                progress,
                max_visits_per_node,
                batch_size,
                **_search_kwargs(timeout, optimizations, max_visits_per_cycle),
            )
            return SearchStream(inner)

        def search_first(
            self,
            *,
            start_nodes: Iterable[int],
            kernel: str,
            params: Mapping[str, Any] | None = None,
            columns: Iterable[str] | None = None,
            max_depth: int | None = None,
            intermediate_states: bool = False,
            progress: bool = False,
            max_visits_per_node: int = 1,
            max_visits_per_cycle: int | None = None,
            optimizations: Mapping[str, Any] | None = None,
            timeout: float | None = None,
        ) -> "SearchPath | None":
            """Return the canonical shallowest path, or raise TimeoutError on expiry."""
            result = self.search(
                start_nodes=start_nodes,
                kernel=kernel,
                params=params,
                columns=columns,
                max_depth=max_depth,
                max_paths=1,
                strategy="bfs",
                parallel=False,
                intermediate_states=intermediate_states,
                progress=progress,
                max_visits_per_node=max_visits_per_node,
                max_visits_per_cycle=max_visits_per_cycle,
                optimizations=optimizations,
                timeout=timeout,
            )
            return result.paths[0] if result.paths else None

        def _ensure_payload_columns(self, columns: Iterable[str] | None) -> None:
            """Project explicit payload columns for a lazy graph's named-kernel search.

            The caller declares LazyFrame payload columns via ``columns``.
            No-op for eager and file-backed graphs.
            """
            if self._lazy_nodes is None or self._lazy_edges is None:
                return
            if columns is None:
                raise ValueError(
                    "named-kernel search on a lazy graph requires 'columns=[...]' "
                    "listing the payload columns the kernel reads (lazy graphs do not "
                    "load payloads until requested). Alternatively build an eager graph."
                )

            wanted = frozenset(columns)
            # The lazy frames carry both node and edge payloads under their own schemas;
            # project the requested columns from each, intersected with what each frame has.
            node_schema = set(self._lazy_nodes.collect_schema().names())
            edge_schema = set(self._lazy_edges.collect_schema().names())
            node_cols = frozenset(c for c in wanted if c in node_schema)
            edge_cols = frozenset(c for c in wanted if c in edge_schema)

            if (
                node_cols == self._loaded_node_cols
                and edge_cols == self._loaded_edge_cols
            ):
                return

            nodes = _collect_stable(
                self._lazy_nodes.select(_payload_projection(node_cols))
            )
            edges = _collect_stable(
                self._lazy_edges.select(_payload_projection(edge_cols))
            )
            self._inner.set_payloads(nodes, edges)
            self._loaded_node_cols = node_cols
            self._loaded_edge_cols = edge_cols

        def bfs(self, start: int, max_depth: int | None = None) -> list[int]:
            """Breadth-first node order from ``start``.

            :param start: Node to start from.
            :param max_depth: Optional depth limit.
            """
            return self._inner.bfs(self._node_id(start), max_depth)

        def dfs(self, start: int, max_depth: int | None = None) -> list[int]:
            """Depth-first node order from ``start``.

            :param start: Node to start from.
            :param max_depth: Optional depth limit.
            """
            return self._inner.dfs(self._node_id(start), max_depth)

        def ancestors_many(self, targets: Iterable[int]) -> list[int]:
            """Return nodes that can reach any target, excluding targets, in BFS order.

            Duplicate targets are ignored; missing targets raise ValueError.
            """
            return self._inner.ancestors_many([self._node_id(node) for node in targets])

        def descendants_many(self, sources: Iterable[int]) -> list[int]:
            """Return nodes reachable from any source, excluding sources, in BFS order.

            Duplicate sources are ignored; missing sources raise ValueError.
            """
            return self._inner.descendants_many(
                [self._node_id(node) for node in sources]
            )

        def shortest_path(self, source: int, target: int) -> list[int] | None:
            """Shortest path between two nodes, or ``None`` if unreachable.

            :param source: Start node.
            :param target: End node.
            """
            inner = self._inner
            if (
                type(self) in (Graph, BidirectionalGraph)
                and type(source) is int
                and type(target) is int
            ):
                count = inner.node_count
                if 0 <= source < count and 0 <= target < count:
                    return inner.shortest_path(source, target)
            return inner.shortest_path(self._node_id(source), self._node_id(target))

        def out_degrees(self) -> dict[int, int]:
            """Return each node's outgoing degree keyed by its graph-local ID."""
            return self._inner.out_degrees()

        def in_degrees(self) -> dict[int, int]:
            """Return each node's incoming degree keyed by its graph-local ID."""
            return self._inner.in_degrees()

        def degrees(self) -> dict[int, int]:
            """Return each node's total degree keyed by its graph-local ID."""
            return self._inner.degrees()

        def weakly_connected_components(self) -> list[list[int]]:
            return self._inner.weakly_connected_components()

    class BidirectionalGraph(Graph):
        """Arrow-backed bidirectional graph."""

        def __init__(
            self,
            nodes: Any = None,
            edges: Any = None,
        ) -> None:
            if nodes is None or edges is None:
                super().__init__(nodes, edges, _bidirectional=True)
                return
            edge_table = build_bidirectional_edges(edges)
            super().__init__(
                nodes,
                edge_table,
            )

    @dataclass(slots=True)
    class SearchPath:
        """One yielded or completed path returned by a traversal."""

        nodes: list[int]
        edges: list[int]
        state: dict[str, Any]
        intermediate_states: list[dict[str, Any]] | None = None

    @dataclass(slots=True)
    class SearchResult:
        """Paths and stats returned by :meth:`Graph.search`."""

        paths: list[SearchPath]
        stats: SearchStats

        @classmethod
        def _from_inner(cls, inner: _rxgraph.SearchResult) -> Self:
            return cls(
                paths=[
                    SearchPath(nodes, edges, state, history)
                    for nodes, edges, state, history in inner._take_paths()
                ],
                stats=inner.stats,
            )

    class SearchStream:
        """Synchronous batches of native search paths, with cumulative statistics."""

        def __init__(self, inner):
            self._inner = inner
            inner._set_path_factory(SearchPath)

        def __iter__(self):
            return self

        def __next__(self) -> list[SearchPath]:
            try:
                return next(self._inner)
            except BaseException:
                self.close()
                raise

        @property
        def stats(self) -> SearchStats:
            return self._inner.stats

        def close(self) -> None:
            self._inner.close()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()

    def _search_kwargs(
        timeout: float | None,
        optimizations: Mapping[str, Any] | None = None,
        max_visits_per_cycle: int | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        if max_visits_per_cycle is not None:
            kwargs["max_visits_per_cycle"] = max_visits_per_cycle
        if optimizations is not None:
            if not isinstance(optimizations, Mapping):
                raise TypeError("optimizations must be a mapping")
            kwargs["optimizations"] = dict(optimizations)
        return kwargs

    def _payload_projection(cols: frozenset[str]) -> list[str]:
        return sorted(cols) or [ID_COL]

    Node.__qualname__ = "Node"
    Edge.__qualname__ = "Edge"

    for cls in (
        Node,
        Edge,
        Graph,
        BidirectionalGraph,
        SearchPath,
        SearchResult,
        SearchStream,
    ):
        cls.__module__ = module_name

    api = {
        "Node": Node,
        "Edge": Edge,
        "Graph": Graph,
        "BidirectionalGraph": BidirectionalGraph,
        "SearchPath": SearchPath,
        "SearchResult": SearchResult,
        "SearchStats": SearchStats,
        "SearchStream": SearchStream,
        "rayon_thread_count": rayon_thread_count,
    }
    namespace.update(api, __all__=tuple(api))
