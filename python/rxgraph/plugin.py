from __future__ import annotations

from array import array
from collections.abc import Hashable, Iterable, Iterator, Mapping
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
    _LabeledTableBuilder,
    _attrs,
    _parse_edge,
    _parse_node,
    build_bidirectional_edges,
    normalize_table,
)

_AUTO_NODE = object()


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
    col = pl.col
    lit = pl.lit
    rayon_thread_count = _rxgraph.rayon_thread_count
    DEFAULT_KERNEL_VISIT = pl.lit(True)
    DEFAULT_KERNEL_STOP = pl.lit(False)
    DEFAULT_SEARCH_STOP = pl.lit(True)

    class Kernel:
        """Traversal kernel built from Polars expressions."""

        __slots__ = ("visit", "next_state", "stop", "initial_state", "emit")

        def __init__(
            self,
            visit: Any | None = None,
            next_state: Mapping[str, Any] | None = None,
            stop: Any | None = None,
            initial_state: Mapping[str, Any] | None = None,
            *,
            emit: Any | None = None,
        ) -> None:
            """
            Create a traversal kernel (defines the logic for visiting and aggregating when traversing the graph).

            :param visit: Predicate per candidate edge. Defaults to true (accepting every edge).
            :param next_state: Returns the next state, with each field in the dict being a Polars expression. Evaluated after each accepted edge.
            :param stop: Emit the accepted path and stop expanding it when this expression is true.
            :param emit: Emit the accepted path and continue expanding it when this expression is true.
            :param initial_state: Dict with each field value (scalar/list/struct) being a Polars expression, representing the starting state values
            """
            self.visit = DEFAULT_KERNEL_VISIT if visit is None else visit
            self.next_state = dict(next_state or {})
            self.stop = DEFAULT_KERNEL_STOP if stop is None else stop
            self.initial_state = dict(initial_state or {})
            self.emit = emit

        def _to_inner(self) -> _rxgraph.Kernel:
            return _rxgraph.Kernel(
                self.visit,
                self.next_state,
                self.stop,
                self.initial_state,
                **({"emit": self.emit} if self.emit is not None else {}),
            )

    @dataclass
    class Node:
        id: Hashable
        payload: dict[str, Any]

    @dataclass
    class Edge:
        id: Hashable
        source: Hashable
        destination: Hashable
        payload: dict[str, Any]

    class Graph:
        """Arrow-backed directed graph."""

        def __init__(
            self,
            nodes: Any = None,
            edges: Any = None,
            *,
            _label_to_id: dict[Hashable, int] | None = None,
            _id_to_label: list[Hashable] | None = None,
            _edge_id_to_label: dict[Hashable, Hashable] | None = None,
            _bidirectional: bool = False,
        ) -> None:
            if (nodes is None) != (edges is None):
                raise TypeError("nodes and edges must both be provided")
            self._bidirectional = _bidirectional
            self._builder: _LabeledTableBuilder | None = None
            self._builder_dirty = False
            if nodes is None:
                self._builder = _LabeledTableBuilder(track_edge_labels=_bidirectional)
                self._builder_dirty = True
                self._native_graph = None
                self._label_to_id = self._builder.label_to_id
                self._id_to_label = None
                self._edge_id_to_label = None
            else:
                self._native_graph = _rxgraph.Graph(
                    normalize_table(nodes), normalize_table(edges)
                )
                self._label_to_id = _label_to_id
                self._id_to_label = _id_to_label
                self._edge_id_to_label = _edge_id_to_label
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
                self._id_to_label = list(tables.id_to_label)
                self._edge_id_to_label = (
                    dict(tables.edge_id_to_label)
                    if tables.edge_id_to_label is not None
                    else None
                )
                self._builder_dirty = False
            return self._native_graph

        @_inner.setter
        def _inner(self, value):
            self._native_graph = value

        def _mutable_builder(self) -> _LabeledTableBuilder:
            if self._builder is None:
                raise TypeError(
                    "graph mutation requires a graph created with Graph() or DiGraph()"
                )
            return self._builder

        def add_node(self, node: Hashable = _AUTO_NODE, **attrs: Any) -> Hashable:
            """Add a node and return its label; omit the label to generate one.

            An existing label updates that node's attributes.
            """
            builder = self._mutable_builder()
            validated = _attrs(attrs, "node")
            if node is _AUTO_NODE:
                node = builder.new_node_label()
            hash(node)
            builder.add_node(node, validated)
            self._builder_dirty = True
            return node

        def add_nodes_from(self, nodes: Iterable[NodeInput]) -> None:
            """Add nodes from labels or ``(label, attributes)`` pairs."""
            builder = self._mutable_builder()
            parsed = []
            for node in nodes:
                label, attrs = _parse_node(node)
                hash(label)
                parsed.append((label, _attrs(attrs or {}, "node")))
            for label, attrs in parsed:
                builder.add_node(label, attrs)
            if parsed:
                self._builder_dirty = True

        def add_edge(self, src: Hashable, dest: Hashable, **attrs: Any) -> int:
            """Add an edge and return its ID, creating either endpoint if needed."""
            edge_id = self._mutable_builder().next_edge_label
            self.add_edges_from([(src, dest, attrs)])
            return edge_id

        def add_edges_from(self, edges: Iterable[EdgeInput]) -> None:
            """Add edges from ``(src, dest)`` or ``(src, dest, attributes)`` tuples."""
            builder = self._mutable_builder()
            parsed = []
            for edge in edges:
                if len(edge) not in (2, 3):
                    raise ValueError(
                        "edges must be (src, dest) or (src, dest, attrs) tuples"
                    )
                src, dest, attrs = _parse_edge(edge)
                hash(src)
                hash(dest)
                parsed.append((src, dest, _attrs(attrs or {}, "edge")))
            for src, dest, attrs in parsed:
                edge_id = builder.next_edge_label
                builder.next_edge_label += 1
                builder.add_edge(src, dest, attrs, edge_id)
                if self._bidirectional:
                    builder.add_edge(dest, src, attrs, edge_id)
            if parsed:
                self._builder_dirty = True

        def remove_node(self, node: Hashable) -> None:
            """Remove a node and all of its incident edges."""
            builder = self._mutable_builder()
            try:
                node_id = builder.label_to_id[node]
            except KeyError as exc:
                raise ValueError(
                    f"node label {node!r} is not present in the graph"
                ) from exc
            _ = self._inner
            keep = [
                i
                for i, (src, dest) in enumerate(
                    zip(builder.edge_srcs, builder.edge_dests)
                )
                if src != node_id and dest != node_id
            ]
            self._retain_edges(keep)
            builder.id_to_label.pop(node_id)
            builder.node_attrs.pop(node_id)
            builder.label_to_id.clear()
            builder.label_to_id.update(
                (label, index) for index, label in enumerate(builder.id_to_label)
            )
            builder.edge_srcs = [src - (src > node_id) for src in builder.edge_srcs]
            builder.edge_dests = [
                dest - (dest > node_id) for dest in builder.edge_dests
            ]
            self._builder_dirty = True

        def remove_edge(self, src: Hashable, dest: Hashable) -> None:
            """Remove one edge between two nodes, including its reverse when bidirectional."""
            builder = self._mutable_builder()
            source = builder.label_to_id.get(src)
            target = builder.label_to_id.get(dest)
            matches = [
                i
                for i, pair in enumerate(zip(builder.edge_srcs, builder.edge_dests))
                if pair == (source, target)
            ]
            if not matches:
                raise ValueError(
                    f"edge ({src!r}, {dest!r}) is not present in the graph"
                )
            _ = self._inner
            selected = matches[0]
            if builder.edge_id_to_label is None:
                removed = {selected}
            else:
                label = builder.edge_id_to_label[selected]
                removed = {
                    i
                    for i, edge_label in builder.edge_id_to_label.items()
                    if edge_label == label
                }
            self._retain_edges(
                [i for i in range(len(builder.edge_srcs)) if i not in removed]
            )
            self._builder_dirty = True

        def _retain_edges(self, indices: list[int]) -> None:
            builder = self._mutable_builder()
            builder.edge_srcs = [builder.edge_srcs[i] for i in indices]
            builder.edge_dests = [builder.edge_dests[i] for i in indices]
            builder.edge_attrs = [builder.edge_attrs[i] for i in indices]
            if builder.edge_ids is not None:
                builder.edge_ids = array("Q", (builder.edge_ids[i] for i in indices))
            if builder.edge_id_to_label is not None:
                builder.edge_id_to_label = {
                    new: builder.edge_id_to_label[old]
                    for new, old in enumerate(indices)
                }

        @classmethod
        def from_edges(
            cls,
            edges: Iterable[EdgeInput],
            *,
            nodes: Iterable[NodeInput] | None = None,
        ) -> Self:
            graph = cls()
            if nodes is not None:
                graph.add_nodes_from(nodes)
            graph.add_edges_from(edges)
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
            Sort the nodes by the ``id`` column, and edges at least by ``src`` and ``dest``.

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
            graph._label_to_id = None
            graph._id_to_label = None
            graph._edge_id_to_label = None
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
            labels = self._id_to_label
            payloads = _payload_frame(inner._node_payloads())
            return (
                Node(
                    labels[node] if labels is not None else node,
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
            labels = self._id_to_label
            edge_labels = self._edge_id_to_label
            payloads = _payload_frame(inner._edge_payloads())
            return (
                Edge(
                    edge_labels[edge] if edge_labels is not None else edge,
                    labels[src] if labels is not None else src,
                    labels[dest] if labels is not None else dest,
                    payloads.row(index, named=True) if payloads.width else {},
                )
                for index, edge, src, dest in inner._edges()
            )

        def __repr__(self) -> str:
            return f"{type(self).__name__}(nodes={self.node_count}, edges={self.edge_count})"

        def to_dot(self) -> str:
            """Return Graphviz DOT with node labels and edge IDs as labels."""

            def quote(value: Any) -> str:
                return (
                    str(value)
                    .replace("\\", "\\\\")
                    .replace('"', '\\"')
                    .replace("\n", "\\n")
                    .replace("\r", "\\r")
                )

            inner = self._inner
            labels = self._id_to_label
            edge_labels = self._edge_id_to_label
            node_indices = {}
            lines = ["digraph {"]
            for index, node in inner._nodes():
                node_indices[node] = index
                label = labels[node] if labels is not None else node
                lines.append(f'    n{index} [label="{quote(label)}"];')
            for _, edge, src, dest in inner._edges():
                label = edge_labels[edge] if edge_labels is not None else edge
                lines.append(
                    f"    n{node_indices[src]} -> n{node_indices[dest]} "
                    f'[label="{quote(label)}"];'
                )
            return "\n".join([*lines, "}", ""])

        @property
        def node_count(self) -> int:
            return self._inner.node_count

        @property
        def edge_count(self) -> int:
            return self._inner.edge_count

        def node_id(self, label: Hashable) -> int:
            """Return the engine graph ID for a node label.

            :param label: Node label, or the raw integer/string ID for table-backed graphs.
            """
            if self._label_to_id is None:
                if not isinstance(label, int | str):
                    raise ValueError(
                        "table-backed graph ids must be integers or strings"
                    )
                return label
            try:
                return self._label_to_id[label]
            except KeyError as exc:
                raise ValueError(
                    f"node label {label!r} is not present in the graph"
                ) from exc

        def search(
            self,
            *,
            start_nodes: Iterable[Hashable],
            visit: Any | None = None,
            next_state: Mapping[str, Any] | None = None,
            stop: Any | None = None,
            emit: Any | None = None,
            initial_state: Mapping[str, Any] | None = None,
            kernel: Kernel | str | None = None,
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
            """Run a stateful traversal.

            Two mutually exclusive modes are supported:

            * **DSL** (default): pass a reusable ``Kernel`` or supply
              ``visit``/``next_state``/``stop``/``emit``/``initial_state`` inline.
            * **Named native kernel**: pass ``kernel`` (the name of a registered Rust
              kernel, e.g. ``"weighted_budget"``) and ``params``. In this mode the DSL
              args (``visit``/``next_state``/``stop``/``emit``/``initial_state``) must not be
              provided.

            :param visit: (DSL) Predicate per candidate edge. Defaults to true (accepting every edge).
            :param next_state: (DSL) Returns the next state, with each field in the dict being a Polars expression. Evaluated after each accepted edge.
            :param stop: (DSL) Emit the accepted path and stop expanding it when true.
            :param emit: (DSL) Emit the accepted path and continue expanding it when true.
            :param initial_state: (DSL) Dict with each field value (scalar/list/struct) being a Polars expression, representing the starting state values
            :param kernel: A DSL Kernel or the name of a registered Rust kernel.
            :param params: Runtime parameters for the named kernel. Node-label-valued
                params under the conventional keys ``target``/``source``/``start``/``node``
                are translated to engine IDs when their value is a known node label;
                all other values pass through unchanged (so raw engine IDs also work).
            :param columns: (legacy ``from_lazy`` named kernels only) Payload
                columns to load before the search. File-backed ``from_parquet`` graphs
                use typed native kernels and do not need this.
            :param max_depth: Maximum accepted-edge depth per path.
            :param max_paths: Stop the search once this many paths have been returned.
            :param timeout: Optional time limit in seconds. Raises TimeoutError on expiry.
            :param strategy: ``"dfs"`` or ``"bfs"``.
            :param parallel: Whether to use parallel traversal when supported.
            :param intermediate_states: Whether to include per-node state history on returned paths (false by default).
            :param progress: Whether to report running counters on stderr (live spinner on a terminal/TTY, plain log lines otherwise).
            :param max_visits_per_node: Maximum occurrences of a node within one path (1 by default, i.e. no revisits).
            :param max_visits_per_cycle: Maximum non-overlapping completions of each directed simple cycle per path; raise the per-node limit to allow cycles.
            :param optimizations: Native kernel options: ``evaluation`` (``"incremental"`` or ``"lazy"``), ``reverse`` and ``release_expanded`` (booleans), and ``memo_capacity`` (nonnegative integer). Any mapping enables target bounds; ``memo_capacity=0`` disables caching. Positive capacity requires an in-memory graph kernel registered through ``boxed_memoizable_run``. DSL searches do not support these options.

            >>> import rxgraph as rxg
            >>> graph = rxg.Graph.from_edges([("a", "b"), ("b", "c")])
            >>> result = graph.search(start_nodes=["a"], max_paths=1)
            >>> result.paths[0].nodes
            ['a', 'b']
            """
            if kernel is not None and any(
                arg is not None
                for arg in (visit, next_state, stop, emit, initial_state)
            ):
                raise ValueError("pass either kernel or inline DSL arguments")
            if isinstance(kernel, str):
                return self._search_named(
                    name=kernel,
                    params=params,
                    columns=columns,
                    start_nodes=start_nodes,
                    max_depth=max_depth,
                    max_paths=max_paths,
                    strategy=strategy,
                    parallel=parallel,
                    intermediate_states=intermediate_states,
                    progress=progress,
                    max_visits_per_node=max_visits_per_node,
                    max_visits_per_cycle=max_visits_per_cycle,
                    optimizations=optimizations,
                    timeout=timeout,
                )
            if kernel is not None and not isinstance(kernel, Kernel):
                raise TypeError("kernel must be a Kernel or a registered name")
            if params is not None or columns is not None:
                raise ValueError("params and columns require a named native kernel")

            if optimizations is not None:
                raise ValueError(
                    "target optimizations require a named graph-native kernel"
                )
            if kernel is None:
                kernel = Kernel(
                    visit,
                    next_state,
                    _default_stop(stop, max_paths, timeout, emit),
                    initial_state,
                    emit=emit,
                )
            self._ensure_payloads(kernel)
            inner = self._inner.search(
                kernel._to_inner(),
                [self.node_id(node) for node in start_nodes],
                max_depth,
                max_paths,
                strategy,
                parallel,
                intermediate_states,
                progress,
                max_visits_per_node,
                **_search_kwargs(timeout, max_visits_per_cycle=max_visits_per_cycle),
            )
            return SearchResult._from_inner(
                inner, self._id_to_label, self._edge_id_to_label
            )

        def search_batches(
            self,
            *,
            start_nodes: Iterable[Hashable],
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
            or ``close()`` to release an unfinished search. DSL streaming is not
            supported yet. Eager typed kernels honor ``parallel``. Lazy Parquet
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
            translated_params = self._translate_params(params or {})
            self._ensure_payload_columns(columns)
            inner = self._inner.search_kernel_batches(
                kernel,
                translated_params,
                [self.node_id(node) for node in start_nodes],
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
            return SearchStream(inner, self._id_to_label, self._edge_id_to_label)

        def search_first(
            self,
            *,
            start_nodes: Iterable[Hashable],
            visit: Any | None = None,
            next_state: Mapping[str, Any] | None = None,
            stop: Any | None = None,
            emit: Any | None = None,
            initial_state: Mapping[str, Any] | None = None,
            kernel: Kernel | str | None = None,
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
                visit=visit,
                next_state=next_state,
                stop=stop,
                emit=emit,
                initial_state=initial_state,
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

        # Conventional param keys whose values may be node labels needing translation.
        _NODE_PARAM_KEYS = frozenset({"target", "source", "start", "node"})

        def _search_named(
            self,
            *,
            name: str,
            params: Mapping[str, Any] | None,
            columns: Iterable[str] | None,
            start_nodes: Iterable[Hashable],
            max_depth: int | None,
            max_paths: int | None,
            strategy: str,
            parallel: bool,
            intermediate_states: bool,
            progress: bool,
            max_visits_per_node: int = 1,
            max_visits_per_cycle: int | None = None,
            optimizations: Mapping[str, Any] | None = None,
            timeout: float | None = None,
        ) -> "SearchResult":
            translated_params = self._translate_params(params or {})
            self._ensure_payload_columns(columns)
            start_node_ids = [self.node_id(node) for node in start_nodes]

            inner = self._inner.search_kernel(
                name,
                translated_params,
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
            return SearchResult._from_inner(
                inner, self._id_to_label, self._edge_id_to_label
            )

        def _translate_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
            """Translate node-label-valued params to engine IDs.

            Only the conventional keys in :attr:`_NODE_PARAM_KEYS` are considered, and
            only when the value is a known node label; everything else passes through
            unchanged (so raw engine IDs work too).
            """
            if self._label_to_id is None:
                return dict(params)
            translated: dict[str, Any] = {}
            for key, value in params.items():
                if (
                    key in self._NODE_PARAM_KEYS
                    and isinstance(value, Hashable)
                    and value in self._label_to_id
                ):
                    translated[key] = self._label_to_id[value]
                else:
                    translated[key] = value
            return translated

        def _ensure_payload_columns(self, columns: Iterable[str] | None) -> None:
            """Project explicit payload columns for a lazy graph's named-kernel search.

            Legacy native kernels can't be introspected for column references like the
            DSL is, so the caller must declare which LazyFrame payload columns to load
            via ``columns``. No-op for eager and file-backed graphs.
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

        def _ensure_payloads(self, kernel: Kernel) -> None:
            """Project and "install" the payload columns a lazy graph's kernel references.

            For lazy graphs, collects only the ``src``/``dest``
            (node) and ``edge`` columns the kernel reads, and swaps them into the native
            graph. Skips re-projection when the required columns are already loaded.
            No-op for eager graphs.
            """
            if self._lazy_nodes is None or self._lazy_edges is None:
                return

            node_cols, edge_cols = _referenced_payload_columns(kernel)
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

        def bfs(self, start: Hashable, max_depth: int | None = None) -> list[Any]:
            """Breadth-first node order from ``start``.

            :param start: Node to start from.
            :param max_depth: Optional depth limit.
            """
            return self._map_nodes(self._inner.bfs(self.node_id(start), max_depth))

        def dfs(self, start: Hashable, max_depth: int | None = None) -> list[Any]:
            """Depth-first node order from ``start``.

            :param start: Node to start from.
            :param max_depth: Optional depth limit.
            """
            return self._map_nodes(self._inner.dfs(self.node_id(start), max_depth))

        def ancestors_many(self, targets: Iterable[Hashable]) -> list[Any]:
            """Return nodes that can reach any target, excluding targets, in BFS order.

            Duplicate targets are ignored; missing targets raise ValueError.
            """
            return self._map_nodes(
                self._inner.ancestors_many([self.node_id(node) for node in targets])
            )

        def descendants_many(self, sources: Iterable[Hashable]) -> list[Any]:
            """Return nodes reachable from any source, excluding sources, in BFS order.

            Duplicate sources are ignored; missing sources raise ValueError.
            """
            return self._map_nodes(
                self._inner.descendants_many([self.node_id(node) for node in sources])
            )

        def shortest_path(self, source: Hashable, target: Hashable) -> list[Any] | None:
            """Shortest path between two nodes, or ``None`` if unreachable.

            :param source: Start node.
            :param target: End node.
            """
            path = self._inner.shortest_path(self.node_id(source), self.node_id(target))
            if path is None:
                return None
            return self._map_nodes(path)

        def out_degrees(self) -> list[int]:
            return self._inner.out_degrees()

        def in_degrees(self) -> list[int]:
            return self._inner.in_degrees()

        def degrees(self) -> list[int]:
            return self._inner.degrees()

        def weakly_connected_components(self) -> list[list[Any]]:
            return [
                self._map_nodes(component)
                for component in self._inner.weakly_connected_components()
            ]

        def _map_nodes(self, nodes: list[int]) -> list[Any]:
            if self._id_to_label is None:
                return nodes
            return [self._id_to_label[node] for node in nodes]

    class DiGraph(Graph):
        """Arrow-backed bidirectional graph."""

        def __init__(
            self,
            nodes: Any = None,
            edges: Any = None,
        ) -> None:
            if nodes is None or edges is None:
                super().__init__(nodes, edges, _bidirectional=True)
                return
            edge_table, edge_id_to_label = build_bidirectional_edges(edges)
            super().__init__(
                nodes,
                edge_table,
                _edge_id_to_label=edge_id_to_label,
            )

    @dataclass(slots=True)
    class SearchPath:
        """One yielded or completed path returned by a traversal."""

        nodes: list[Any]
        edges: list[Any]
        state: dict[str, Any]
        intermediate_states: list[dict[str, Any]] | None = None

    @dataclass(slots=True)
    class SearchResult:
        """Paths and stats returned by :meth:`Graph.search`."""

        paths: list[SearchPath]
        stats: SearchStats

        @classmethod
        def _from_inner(
            cls,
            inner: _rxgraph.SearchResult,
            id_to_label: list[Hashable] | None,
            edge_id_to_label: dict[Hashable, Hashable] | None,
        ) -> Self:
            return cls(
                paths=_consume_path_rows(
                    inner._take_paths(), id_to_label, edge_id_to_label
                ),
                stats=inner.stats,
            )

    def _consume_path_rows(rows, id_to_label, edge_id_to_label):
        return [
            SearchPath(
                nodes=_map_search_nodes(nodes, id_to_label),
                edges=_map_search_edges(edges, edge_id_to_label),
                state=state,
                intermediate_states=history,
            )
            for nodes, edges, state, history in rows
        ]

    class SearchStream:
        """Synchronous batches of native search paths, with cumulative statistics."""

        def __init__(self, inner, id_to_label, edge_id_to_label):
            self._inner = inner
            self._id_to_label = id_to_label
            self._edge_id_to_label = edge_id_to_label
            self._native_paths = id_to_label is None and edge_id_to_label is None
            if self._native_paths:
                inner._set_path_factory(SearchPath)

        def __iter__(self):
            return self

        def __next__(self) -> list[SearchPath]:
            try:
                rows = next(self._inner)
                if self._native_paths:
                    return rows
                return _consume_path_rows(
                    rows, self._id_to_label, self._edge_id_to_label
                )
            except BaseException:
                self.close()
                raise

        @property
        def stats(self) -> SearchStats:
            return self._inner.stats

        def close(self) -> None:
            self._inner.close()
            self._id_to_label = None
            self._edge_id_to_label = None

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()

    def _map_search_nodes(
        nodes: list[Any], id_to_label: list[Hashable] | None
    ) -> list[Any]:
        if id_to_label is None:
            return nodes
        return [id_to_label[node] for node in nodes]

    def _map_search_edges(
        edges: list[Any],
        edge_id_to_label: dict[Hashable, Hashable] | None,
    ) -> list[Any]:
        if edge_id_to_label is None:
            return edges
        return [edge_id_to_label[edge] for edge in edges]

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

    def _default_stop(
        stop: Any | None,
        max_paths: int | None,
        timeout: float | None,
        emit: Any | None = None,
    ) -> Any:
        if stop is not None:
            return stop
        if emit is not None:
            return DEFAULT_KERNEL_STOP
        if max_paths is None and timeout is None:
            raise TypeError(
                "search() requires 'stop', 'max_paths', or 'timeout' (or an 'emit' predicate)"
            )
        return DEFAULT_SEARCH_STOP

    def _referenced_payload_columns(
        kernel: Kernel,
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Return the (node_columns, edge_columns) a kernel reads.

        DSL columns are scoped: ``src.<field>``/``dest.<field>`` resolve to node payload
        columns and ``edge.<field>`` to edge payload columns. ``state.*`` and ``*.id``
        columns need no payload projection and are ignored.
        """
        node_cols: set[str] = set()
        edge_cols: set[str] = set()

        exprs: list[Any] = [kernel.visit, kernel.stop]
        if kernel.emit is not None:
            exprs.append(kernel.emit)
        exprs.extend(kernel.next_state.values())
        exprs.extend(kernel.initial_state.values())

        for expr in exprs:
            if not isinstance(expr, pl.Expr):
                continue
            for name in expr.meta.root_names():
                scope, _, field = name.partition(".")
                if not field or field == ID_COL:
                    continue
                if scope in ("src", "dest"):
                    node_cols.add(field)
                elif scope == "edge" and field not in {SRC_COL, DEST_COL}:
                    edge_cols.add(field)

        return frozenset(node_cols), frozenset(edge_cols)

    def _payload_projection(cols: frozenset[str]) -> list[str]:
        return sorted(cols) or [ID_COL]

    Node.__qualname__ = "Node"
    Edge.__qualname__ = "Edge"

    for cls in (
        Kernel,
        Node,
        Edge,
        Graph,
        DiGraph,
        SearchPath,
        SearchResult,
        SearchStream,
    ):
        cls.__module__ = module_name

    api = {
        "Node": Node,
        "Edge": Edge,
        "Graph": Graph,
        "DiGraph": DiGraph,
        "Kernel": Kernel,
        "SearchPath": SearchPath,
        "SearchResult": SearchResult,
        "SearchStats": SearchStats,
        "SearchStream": SearchStream,
        "col": col,
        "lit": lit,
        "rayon_thread_count": rayon_thread_count,
    }
    namespace.update(api, __all__=tuple(api))
