# rxgraph

Fast graph algorithms and stateful path search for Rust and Python. A search
kernel can read node and edge data, carry state along each path, and decide
which paths to return.

## Python

Install with `uv add rxgraph polars` or `pip install rxgraph polars`.
Requires Python 3.11+ and Polars 1.x (1.40.1 or newer) or 2.x.

Build a graph from Python labels and attributes. This search tracks the total
fare and returns a route to `"airport"` within the budget.

```pycon
>>> import rxgraph as rxg
>>> graph = rxg.Graph.from_edges([
...     ("home", "station", {"fare": 2}),
...     ("station", "airport", {"fare": 3}),
...     ("home", "airport", {"fare": 12}),
... ])
>>> graph.shortest_path("home", "airport")
['home', 'airport']
>>> fare = rxg.col("state.fare") + rxg.col("edge.fare")
>>> kernel = rxg.Kernel(
...     initial_state={"fare": 0},
...     visit=fare <= 5,
...     next_state={"fare": fare},
...     stop=rxg.col("dest.id") == rxg.lit("airport"),
... )
>>> result = graph.search(start_nodes=["home"], kernel=kernel)
>>> result.paths[0].nodes
['home', 'station', 'airport']
>>> result.paths[0].state
{'fare': 5}

>>> prefixes = graph.search(start_nodes=["home"], emit=rxg.lit(True))
>>> [path.nodes for path in prefixes.paths]
[['home', 'station'], ['home', 'station', 'airport'], ['home', 'airport']]

```

`emit` returns a matching path and continues exploring from it. `stop` returns
the path and stops that branch.

Use `Graph()` with `add_node` and `add_edge` to build incrementally. Edge
endpoints are added automatically. Graphs built with `from_edges` can also be
modified using `add_node`, `add_edge`, `remove_node`, and `remove_edge`.
The native graph rebuilds on the next read after a change. `Graph` is directed
and `BidirectionalGraph` adds reverse edges. Homogeneous string or unsigned
integer node labels are used directly as IDs, including in search expressions
and named-kernel parameters. For mixed or other hashable labels, use
`graph.node_id(label)` when passing an ID to an expression or native kernel.
Those mapped IDs can change when the graph is mutated.

```python
graph = rxg.Graph()
home = graph.add_node(name="Home")  # Returns a generated ID; a label can be supplied.
airport = graph.add_node("airport", name="Airport")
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
tables require `id`, `src`, and `dest`. Identity columns use unsigned integer
IDs or strings.

## Rust

Pass node IDs and `(edge_id, source, destination)` tuples to build the graph
directly from Rust data.

```rust
use std::result::Result;
use rxgraph::{Graph, GraphId};

fn main() -> Result<(), rxgraph::GraphError> {
    let graph = Graph::from_parts(
        ["home", "station", "airport"],
        [("train-1", "home", "station"), ("train-2", "station", "airport")],
    )?;
    assert_eq!(
        graph.shortest_path("home", "airport")?,
        Some(vec![GraphId::from("home"), GraphId::from("station"), GraphId::from("airport")]),
    );
    Ok(())
}
```

Use `graph.search(kernel, options)` with a Rust `Kernel` on typed graphs
or a `DslKernel` on columnar graphs.
For a custom parallel BFS over Rust structs, the runnable example builds a
graph with `Graph::from_parts`. The kernel reads station and route payloads
from its context. `Graph::from_parquet_lazy` supplies typed payloads from files
to the same kernel API.

```sh
cargo run -p rxgraph --example parallel_bfs
```

Mutable typed graphs can generate IDs or accept explicit IDs. Reusing an ID
replaces its payload; for edges it also updates the endpoints.

```rust
use rxgraph::Graph;
# fn main() -> Result<(), rxgraph::GraphError> {
let mut graph = Graph::new::<&str, u32>()?;
let home = graph.add_node(None, "Home");
let airport = graph.add_node(Some(42_u64.into()), "Airport");
let edge = graph.add_edge(None, home, airport, 12)?;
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
edge labels are their external IDs; formatting does not load payloads.

Rust iterators return per-item results so custom and lazy stores can report
payload loading errors. Edge iteration is grouped by source node.

## More examples

- [Custom parallel BFS with Rust payloads](crates/rxgraph/examples/parallel_bfs.rs)
- [Search an infinite grid in Rust and Python](examples/rust-kernel-plugin/README.md#implicit-grid)
- [Rust API, target-aware search, and streaming](crates/rxgraph/README.md)
- [Expose a Rust kernel to Python](examples/rust-kernel-plugin/README.md)
- [Python search with list and struct state](examples/nyc_taxi_zone_search.py)
- [Native performance benchmarks](benches/native_acceptance.py)
