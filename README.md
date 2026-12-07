# rxgraph

Fast graph algorithms and stateful path search for Rust and Python. A search
kernel can read node and edge data, carry state along each path, and decide
which paths to return.

## Python

Install with `uv add rxgraph polars` or `pip install rxgraph polars`.
Requires Python 3.11+ and Polars 1.x (1.40.1 or newer) or 2.x.

Build a graph from graph-local node IDs and attributes. This search tracks the total
fare and returns a route to node `2` within the budget.

```pycon
>>> import rxgraph as rxg
>>> graph = rxg.Graph.from_edges([
...     (0, 1, {"fare": 2}),
...     (1, 2, {"fare": 3}),
...     (0, 2, {"fare": 12}),
... ])
>>> graph.shortest_path(0, 2)
[0, 2]
>>> result = graph.search(
...     start_nodes=[0], kernel="weighted_budget",
...     params={"weight_col": "fare", "budget": 5, "target": 2},
... )
>>> result.paths[0].nodes
[0, 1, 2]
>>> result.paths[0].state
{'spent': 5}

```

Use `Graph()` with `add_node` and `add_edge` to build incrementally, and
`update_node` to change node attributes. IDs are
zero-based positions in the graph. Removing a node or edge shifts later IDs.
`from_edges` infers nodes up to the largest endpoint. Graphs built with it are
mutable; the native graph rebuilds on the next read after a change. `Graph` is
directed and `BidirectionalGraph` assigns distinct IDs to reverse edges.

```python
graph = rxg.Graph()
home = graph.add_node(name="Home")
airport = graph.add_node(name="Airport")
edge = graph.add_edge(home, airport, fare=12)  # Returns an edge ID.
for node in graph.nodes():
    print(node)
for edge in graph.edges():
    print(edge)
```

Iterators retain a snapshot of mutable graphs. Lazy graph payloads are read in
batches as iteration advances. `BidirectionalGraph.edges()` includes both directions.
Use `graph.to_dot()` for a Graphviz DOT representation labeled with node and edge IDs.

For columnar data, pass Polars DataFrames to `Graph(nodes, edges)` or use
`Graph.from_lazy` and `Graph.from_parquet`. Node tables require `id` and edge
tables require `id`, `src`, and `dest`. IDs are unsigned integers matching the row positions.

## Rust

Build topology from unit node rows and `(source, destination)` edge tuples.
IDs are assigned in input order.

```rust
use rxgraph::{Graph, GraphId};

fn main() -> Result<(), rxgraph::GraphError> {
    let graph = Graph::from_parts([(), (), ()], [(0_usize, 1_usize), (1, 2)])?;
    assert_eq!(graph.shortest_path(GraphId(0), GraphId(2))?, Some(vec![GraphId(0), GraphId(1), GraphId(2)]));
    Ok(())
}
```

Use `graph.search(kernel, options)` with a Rust `Kernel` on typed graphs
or a columnar kernel on Arrow-backed graphs.
For a custom parallel BFS over Rust structs, the runnable example builds a
graph with `Graph::from_parts`. The kernel reads station and route payloads
from its context. `Graph::from_parquet_lazy` supplies typed payloads from files
to the same kernel API.

```sh
cargo run -p rxgraph --example parallel_bfs
```

Mutable typed graphs assign IDs when nodes and edges are added. Removing an
item shifts later IDs.

```rust
use rxgraph::Graph;
# fn main() -> Result<(), rxgraph::GraphError> {
let mut graph = Graph::new::<&str, u32>()?;
let home = graph.add_node("Home");
let airport = graph.add_node("Airport");
let edge = graph.add_edge(home, airport, 12)?;
for node in graph.nodes() {
    println!("{}", node?);
}
for edge in graph.edges() {
    println!("{}", edge?);
}
# Ok(())
# }
```

Use `format!("{}", graph.dot())` to export topology as Graphviz DOT. Node and
edge labels are their graph-local IDs; formatting does not load payloads.

Rust iterators return per-item results so custom and lazy stores can report
payload loading errors. Edge iteration is grouped by source node.

## Topology benchmarks

Directed graphs with 1–40M nodes and up to four forward edges per node, measured
on an Apple M3 Max in release mode. Each value is the median of three
interleaved runs; memory is peak process RSS in decimal MB.

| Case | rxgraph ms | Petgraph ms | igraph ms | rxgraph MB | Petgraph MB | igraph MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M nodes, build | 12.50 | 8.24 | 51.56 | 140 | 176 | 346 |
| 1M nodes, BFS | 7.88 | 22.29 | 25.05 | 154 | 185 | 349 |
| 5M nodes, build | 64.40 | 41.13 | 258.71 | 668 | 848 | 1,722 |
| 5M nodes, BFS | 38.47 | 109.90 | 124.14 | 734 | 889 | 1,765 |
| 20M nodes, build | 258.33 | 166.96 | 1,102.94 | 2,648 | 3,368 | 6,882 |
| 20M nodes, BFS | 155.20 | 442.21 | 511.06 | 2,909 | 3,533 | 7,047 |
| 40M nodes, build | 507.64 | 341.67 | 2,348.96 | 5,288 | 6,728 | 13,762 |
| 40M nodes, BFS | 312.41 | 887.63 | 1,006.04 | 5,809 | 7,054 | 14,090 |

The Rust comparison uses rxgraph and Petgraph 0.8.3 with unit payloads; igraph
0.10.17 uses its native C API. Petgraph preallocates capacity. igraph builds
incoming as well as outgoing indexes, and its build includes conversion of the
shared edge input to an endpoint vector. Input generation is outside the build
timer but included in RSS. BFS materializes visited IDs; search RSS includes
construction. These synthetic results do not cover stateful search or mutation.

To reproduce on macOS or Linux, install igraph with CMake package metadata,
then run (use the benchmark executable path printed by Cargo):

```sh
cargo bench -p rxgraph --bench petgraph_memory --no-run
cmake -S benches/igraph-comparison -B /tmp/igraph-comparison -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/igraph-comparison
python3 benches/compare_topology.py --rxgraph-bin /path/to/petgraph_memory --igraph-bin /tmp/igraph-comparison/igraph_comparison
```

## More examples

- [Custom parallel BFS with Rust payloads](crates/rxgraph/examples/parallel_bfs.rs)
- [Search an infinite grid in Rust and Python](examples/rust-kernel-plugin/README.md#implicit-grid)
- [Rust API, target-aware search, and streaming](crates/rxgraph/README.md)
- [Expose a Rust kernel to Python](examples/rust-kernel-plugin/README.md)
- [Native performance benchmarks](benches/native_acceptance.py)
