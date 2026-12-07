from collections.abc import Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from os import PathLike
from typing import Any, Literal, Self, TypeVar

from polars import DataFrame, LazyFrame

NodeLabel = TypeVar("NodeLabel", bound=Hashable)
GraphId = int | str

def rayon_thread_count() -> int:
    """Return the Rayon worker thread count used by rxgraph."""
    ...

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
        nodes: DataFrame | list[tuple[str, DataFrame]] | None = None,
        edges: DataFrame | list[tuple[str, DataFrame]] | None = None,
    ) -> None:
        """Build an empty mutable graph or a graph from node and edge tables.

        Nodes require ``id`` and edges require ``id``, ``src``, and ``dest``.
        All ID columns must be either UInt64 or string. Optional ``type``
        columns must be string when present.
        """
        ...

    def add_node(self, node: Hashable = ..., **attrs: Any) -> Hashable: ...
    def add_nodes_from(
        self, nodes: Iterable[NodeLabel | tuple[NodeLabel, Mapping[str, Any]]]
    ) -> None: ...
    def add_edge(self, src: Hashable, dest: Hashable, **attrs: Any) -> int: ...
    def add_edges_from(
        self,
        edges: Iterable[
            tuple[NodeLabel, NodeLabel] | tuple[NodeLabel, NodeLabel, Mapping[str, Any]]
        ],
    ) -> None: ...
    def remove_node(self, node: Hashable) -> None: ...
    def remove_edge(self, src: Hashable, dest: Hashable) -> None: ...
    def nodes(self) -> Iterator[Node]: ...
    def edges(
        self,
    ) -> Iterator[Edge]: ...
    @classmethod
    def from_edges(
        cls,
        edges: Iterable[
            tuple[NodeLabel, NodeLabel] | tuple[NodeLabel, NodeLabel, Mapping[str, Any]]
        ],
        *,
        nodes: Iterable[NodeLabel | tuple[NodeLabel, Mapping[str, Any]]] | None = None,
    ) -> Self:
        """Build a directed graph from Python node labels and edge tuples."""
        ...

    @classmethod
    def from_lazy(cls, nodes: LazyFrame, edges: LazyFrame) -> Self:
        """Build a graph from Polars ``LazyFrame``s, deferring payload columns.

        Only identity/topology columns (``id`` for nodes; ``id``/``src``/``dest``
        for edges, plus optional ``type``) are collected at construction. Payload
        columns are pulled lazily at :meth:`search` time, projected to only the
        columns the kernel references, bounding resident payload memory.
        """
        ...

    @classmethod
    def from_parquet(
        cls,
        nodes: str | PathLike[str],
        edges: str | PathLike[str],
        *,
        payloads: Literal["eager", "lazy"] = "eager",
    ) -> Self:
        """Build a file-backed graph from Parquet node and edge tables."""
        ...

    def to_dot(self) -> str: ...
    @property
    def node_count(self) -> int: ...
    @property
    def edge_count(self) -> int: ...
    def node_id(self, label: Hashable) -> GraphId:
        """Return the graph ID for a label; it may change after graph mutation."""
        ...
    def search(
        self,
        *,
        start_nodes: Iterable[Hashable],
        kernel: str,
        params: Mapping[str, Any] | None = None,
        columns: Iterable[str] | None = None,
        max_depth: int | None = None,
        max_paths: int | None = None,
        strategy: Literal["dfs", "bfs"] = "dfs",
        parallel: bool = True,
        intermediate_states: bool = False,
        progress: bool = False,
        max_visits_per_node: int = 1,
        max_visits_per_cycle: int | None = None,
        optimizations: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> SearchResult:
        """Run a stateful traversal using a registered Rust kernel."""
        ...
    def search_batches(
        self,
        *,
        start_nodes: Iterable[Hashable],
        kernel: str,
        params: Mapping[str, Any] | None = None,
        columns: Iterable[str] | None = None,
        max_depth: int | None = None,
        max_paths: int | None = None,
        strategy: Literal["dfs", "bfs"] = "dfs",
        parallel: bool = True,
        intermediate_states: bool = False,
        progress: bool = False,
        max_visits_per_node: int = 1,
        max_visits_per_cycle: int | None = None,
        batch_size: int = 1024,
        optimizations: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> SearchStream: ...
    def search_first(
        self,
        *,
        start_nodes: Iterable[Hashable],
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
    ) -> SearchPath | None: ...
    def bfs(self, start: Hashable, max_depth: int | None = None) -> list[Any]:
        """Return nodes reachable from ``start`` in breadth-first order."""
        ...
    def dfs(self, start: Hashable, max_depth: int | None = None) -> list[Any]:
        """Return nodes reachable from ``start`` in depth-first pre-order."""
        ...
    def ancestors_many(self, targets: Iterable[Hashable]) -> list[Any]:
        """Return nodes that can reach any target, excluding targets, in BFS order."""
        ...
    def descendants_many(self, sources: Iterable[Hashable]) -> list[Any]:
        """Return nodes reachable from any source, excluding sources, in BFS order."""
        ...
    def shortest_path(self, source: Hashable, target: Hashable) -> list[Any] | None:
        """Return an unweighted directed shortest path, if one exists."""
        ...
    def out_degrees(self) -> dict[Hashable, int]:
        """Return out-degree for each node in node insertion order."""
        ...
    def in_degrees(self) -> dict[Hashable, int]:
        """Return in-degree for each node in node insertion order."""
        ...
    def degrees(self) -> dict[Hashable, int]:
        """Return total directed degree for each node in node insertion order."""
        ...
    def weakly_connected_components(self) -> list[list[Any]]:
        """Return weakly connected components, ignoring edge direction."""
        ...

class BidirectionalGraph(Graph):
    """Arrow-backed bidirectional graph."""

    def __init__(
        self,
        nodes: DataFrame | list[tuple[str, DataFrame]] | None = None,
        edges: DataFrame | list[tuple[str, DataFrame]] | None = None,
    ) -> None:
        """Build an empty mutable bidirectional graph or from node and edge tables.

        Each input edge is available in both directions. Reverse rows receive
        synthetic engine IDs, but traversal path edges are mapped back to the
        original input edge IDs.
        """
        ...

    @classmethod
    def from_edges(
        cls,
        edges: Iterable[
            tuple[NodeLabel, NodeLabel] | tuple[NodeLabel, NodeLabel, Mapping[str, Any]]
        ],
        *,
        nodes: Iterable[NodeLabel | tuple[NodeLabel, Mapping[str, Any]]] | None = None,
    ) -> Self:
        """Build a bidirectional graph from Python node labels and edge tuples."""
        ...

class SearchStats:
    """Counters collected while searching."""

    @property
    def start_nodes(self) -> int: ...
    @property
    def path_entries(self) -> int: ...
    @property
    def evaluated_edges(self) -> int: ...
    @property
    def parallel_edges(self) -> int: ...
    @property
    def accepted_edges(self) -> int: ...
    @property
    def stopped_paths(self) -> int: ...
    @property
    def rejected_edges(self) -> int: ...
    @property
    def skipped_revisits(self) -> int: ...
    @property
    def max_depth(self) -> int: ...
    @property
    def materialized_node_payloads(self) -> int: ...
    @property
    def materialized_edge_payloads(self) -> int: ...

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

class SearchStream:
    """Native path batches; use close() or a context manager for early termination."""
    def __iter__(self) -> SearchStream: ...
    def __next__(self) -> list[SearchPath]: ...
    @property
    def stats(self) -> SearchStats: ...
    def close(self) -> None: ...
    def __enter__(self) -> SearchStream: ...
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None: ...
