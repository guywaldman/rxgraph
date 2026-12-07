# rxgraph

Graph algorithms and stateful path search for Rust and Python.

## Python

Install with `pip install rxgraph` (Python 3.11+).

```python
import rxgraph as rxg

graph = rxg.Graph.from_edges([(0, 1, {"fare": 2}), (1, 2, {"fare": 3})])

result = graph.search(
    start_nodes=[0],
    kernel="weighted_budget",
    params={"weight_col": "fare", "budget": 5, "target": 2},
)
print(result.paths[0].nodes)  # [0, 1, 2]
print(result.paths[0].state)  # {'spent': 5}
```

## Rust

Add rxgraph with `cargo add rxgraph`.

```rust
use rxgraph::{Graph, GraphId};

fn main() -> Result<(), rxgraph::GraphError> {
    let graph = Graph::from_parts([(), (), ()], [(0_usize, 1_usize), (1, 2)])?;
    let path = graph.shortest_path(GraphId(0), GraphId(2))?;

    assert_eq!(path, Some(vec![GraphId(0), GraphId(1), GraphId(2)]));
    Ok(())
}
```

Node and edge IDs are graph-local positions; removing an item shifts later IDs.
See the [Rust guide](crates/rxgraph/README.md) for more examples.

## Topology benchmarks

Median of three runs on an Apple M3 Max. Directed graphs have up to four edges
per node; memory is peak process RSS in MB.

| Case | rxgraph ms | Petgraph ms | igraph ms | rxgraph MB | Petgraph MB | igraph MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20M nodes, build | 258.33 | 166.96 | 1,102.94 | 2,648 | 3,368 | 6,882 |
| 20M nodes, BFS | 155.20 | 442.21 | 511.06 | 2,909 | 3,533 | 7,047 |
| 40M nodes, build | 507.64 | 341.67 | 2,348.96 | 5,288 | 6,728 | 13,762 |
| 40M nodes, BFS | 312.41 | 887.63 | 1,006.04 | 5,809 | 7,054 | 14,090 |

Petgraph 0.8.3 preallocates capacity; igraph 0.10.17 builds incoming and
outgoing indexes and converts the edge input during build. RSS includes input
and, for search, construction.
[Benchmark runner](benches/compare_topology.py).
