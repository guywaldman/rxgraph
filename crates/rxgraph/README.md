# rxgraph

Fast graph algorithms and stateful path search for Rust and Python.

## Rust quickstart

```rust
use std::result::Result;
use rxgraph::{DslExpr as e, DslKernel, Graph, GraphId, SearchOptions};

fn main() -> Result<(), rxgraph::GraphError> {
    let graph = Graph::from_topology(
        ["a", "b", "c"],
        [("ab", "a", "b"), ("bc", "b", "c")],
    )?;
    let kernel = DslKernel::new(
        e::bool_lit(true),
        [],
        e::dest_id().eq(e::string_lit("c")),
        [],
    );
    let result = graph.search(kernel, SearchOptions::new(["a"]))?;
    assert_eq!(
        result.paths[0].nodes,
        [GraphId::Str("a"), GraphId::Str("b"), GraphId::Str("c")],
    );
    Ok(())
}
```

`Graph::from_topology` takes all node IDs and `(edge_id, source, destination)`
tuples. Use `u64` IDs or string IDs throughout. The graph supports isolated
nodes, self-loops, and parallel edges.

For columnar data, use `Graph::from_arrow` or `Graph::from_parquet`. Nodes
need `id` and edges need `id`, `src`, and `dest`. Parquet also accepts
`src_id` and `dest_id`. Extra columns are available to kernels.

Use `graph.search(kernel, options)` with a `DslKernel` for columnar graphs
and a Rust `Kernel` for typed graphs. Set depth, path count, timeout, and
other limits through `SearchOptions`. `search_first` returns the shallowest
matching path in stable order. For topology queries use `bfs`, `dfs`,
`shortest_path`, degree methods, and `weakly_connected_components`.

Use `bfs_with` or `dfs_with` to observe the edges that discover nodes. These
are ordinary traversals: nodes are visited once globally.

```rust,ignore
graph.bfs_with("home", None, |src, edge, dest, depth| {
    println!("{src} --{edge}--> {dest} at depth {depth}");
})?;
```

For a path search with a closure, typed graphs also offer `search_with`:

```rust,ignore
let result = graph.search_with(
    0_u32,
    |cx| -> Result<_, rxgraph::GraphError> {
        let cost = cx.state() + cx.edge()?.cost;
        Ok(if cost > 100 {
            Transition::Reject
        } else {
            Transition::Yield(cost)
        })
    },
    SearchOptions::new(["home"]),
)?;
```

Unlike `bfs_with` and `dfs_with`, `search_with` enumerates paths, and its
revisit and other limits apply per path. It uses the configured search strategy
(breadth-first by default) and supports parallel execution. Each start receives
a clone of the supplied initial state; implement `Kernel` when initial state
must depend on the starting node. Columnar and implicit graphs also provide
`search_with`, using their corresponding edge contexts. To track path depth in
a transition, keep it in the state and increment it after each accepted edge.

A kernel can return `Transition::Yield(state)` to emit a path and continue
expanding it, or `Transition::Complete(state)` to emit it and stop that
branch. For DSL searches, `.with_emit(expression)` provides the same behavior;
`stop` still emits and stops. In Python, pass `emit=expression` to `search`
or `Kernel`. If both expressions match, the path is emitted once and stops.
`max_paths` counts yielded and completed paths, while `stats.stopped_paths`
counts only completed paths.

To limit how often each distinct cycle completes within a path, set
`max_visits_per_cycle: Some(n)` in `SearchOptions`. A cycle is a directed
simple cycle identified by its edge IDs; rotations are equivalent, parallel
edges distinguish cycles, and overlapping rotations of one traversal are
counted once. `Some(0)` disallows completing any simple cycle. The separate
`max_visits_per_node` limit still applies and defaults to 1, so raise it to
allow cycles. The cycle limit defaults to `None` and adds no per-path storage
when disabled. When enabled, checking a completed cycle scans its path and may
allocate temporary memory proportional to path depth.

A Rust `Kernel` chooses its own `Error` type; use `std::convert::Infallible`
when it cannot fail. Typed searches return `SearchError::Kernel(error)` for
that error and `SearchError::Graph(error)` for graph or storage failures.
`GraphError` implements `std::error::Error` and exposes a `kind()` and source.

## Typed payloads

Build a typed graph by providing each node and edge row once.

```rust,ignore
let graph = Graph::from_parts(
    [(1_u64, station_a), (2, station_b)],
    [(10_u64, 1, 2, route)],
)?;
let result = graph.search(TripKernel { destination: 2, limit }, options)?;
```

`Graph::from_parts` stores the payloads in memory. A `Kernel` reads
them through its context. The [parallel BFS example](examples/parallel_bfs.rs)
uses station and route metadata to track travel time and fare.
Use `Graph::new::<Node, Edge>()?` to start with an empty typed graph. The
resulting graph supports `add_node`, `add_edge`, `remove_node`, and
`remove_edge`. Each edit rebuilds its compact topology, and node removal also
removes incident edges.

```sh
cargo run -p rxgraph --example parallel_bfs
```

`Graph::from_parquet_lazy::<Station, Route>(nodes, edges)` builds the same
typed graph API from files. It reads IDs and endpoints up front, then batches
payload reads in serial searches. Payload types implement
`TryFrom<ArrowRow<'_>>`, and decoded rows stay cached for the graph's
lifetime. Searches over in-memory rows can run in parallel.

For graphs generated on demand, `ImplicitGraph::new(neighbors)` assigns IDs
and caches generated nodes and edges. Pass starting node payloads directly to
each search, for example `graph.search_first([start], kernel, options)`. The
[infinite grid example](examples/infinite_graph.rs) searches such a graph
with a depth limit. Use `ImplicitGraph::with_edges` for edge payloads.
Implicit searches run serially.

For custom storage, implement `native::GraphStore` and attach it with
`graph.with_store(store)?`. The store supplies rows by internal ID and can
implement batched prefetch. Topology algorithms are available directly on
the graph. A backend can also provide adjacency.

For columnar plugin kernels, bind primitive fields once with
`graph.node_field` or `graph.edge_field` and read them through
`plugin::ColumnarEdgeCtx`.

## Native result streams

`graph.search_batches(kernel, options, size)` pulls batches of up to `size`
paths. The stream retains traversal state between calls and exposes
`stats()` and `close()`. The global path limit applies across batches.
Parallel path order is unspecified. Use `rxgraph::native::search_batches`
for custom adjacency or call `search_batches` directly on a typed graph.

## Target-aware native search

A kernel can implement `possible_targets` to bound where a path may end.
Return `None` for an unknown bound, an empty slice for an impossible prefix,
or a slice of possible graph-local node IDs. Each bound must include every
valid ending for that prefix and its continuations. Bounds are intersected
along a path, so treat the hook as deterministic and free of side effects.

Use `options.with_optimizations(TargetOptions { ... })` to opt in.

- `evaluation` selects incremental evaluation or lazy replay. Use deterministic transitions with lazy replay.
- `reverse` builds reverse reachability from known start bounds. Streams prepare it on the first pull.
- `release_expanded` can reduce peak BFS memory when state history is disabled.

Use `Graph::reach_index` to reuse named target sets across searches on the same
graph. `Graph::cached` shares derived data per graph, type, and key. Include
every dependency in the key. Columnar kernels can implement
`plugin::MemoizableKernel` to cache transitions whose state keys imply
identical transition behavior.

## Python

Install with `uv add rxgraph polars` or `pip install rxgraph polars`.

```python
import rxgraph as rxg

graph = rxg.Graph.from_edges([("a", "b"), ("b", "c")])
assert graph.shortest_path("a", "c") == ["a", "b", "c"]
```

See the [Python quickstart](../../README.md#python) for a stateful Polars
search. To call a Rust kernel from Python, enable the `python` feature and
register the kernel with `rxgraph::plugin!` or `rxgraph::typed_plugin!`.
Typed plugins implement `rxgraph::plugin::TypedKernel` and decode payloads
from `ArrowRow`. Boxed typed runners use `run` and `stream` with a
`TypedSource` to choose Arrow, cached Arrow, or lazy Parquet. For a full example, see the
[Python plugin guide](../../examples/rust-kernel-plugin/README.md).
