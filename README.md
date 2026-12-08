# rxgraph

rxgraph is a vision for what a hyper-performant graph library could be.<br>
It addresees a gap in leading graph libraries: the ability to search a graph with **arbitrary state, constraints and complex state transitions** during traversal.

rxgraph is a Rust crate ([crates.io/crates/rxgraph](https://crates.io/crates/rxgraph)) with a Python wrapper ([PyPI](https://pypi.org/project/rxgraph/)).
While supporting small scales, it is primarily designed for in-memory processing of **large graphs** (hundreds of millions of nodes) and **arbitrarily complex search problems**.

## Python

Install with `uv add rxgraph` or `pip install rxgraph` (Python 3.11+).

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
use rxgraph::{Graph, NodeId};

fn main() -> Result<(), rxgraph::GraphError> {
    let graph = Graph::from_parts([(), (), ()], [(0_usize, 1_usize), (1, 2)])?;
    let path = graph.shortest_path(NodeId(0), NodeId(2))?;

    assert_eq!(path, Some(vec![NodeId(0), NodeId(1), NodeId(2)]));
    Ok(())
}
```

Store a typed graph as `Graph<Node, Edge>`. Node and edge IDs are graph-local
positions; removing an item shifts later IDs.
See the [Rust guide](crates/rxgraph/README.md) for more examples.

## Benchmarks

Median of three interleaved, single-threaded release runs on an Apple M3 Max and Rust 1.100.

![rxgraph and petgraph benchmark comparison](benches/topology-benchmark.svg)

Ratios are petgraph divided by rxgraph; values above 1× favor rxgraph.

Each operation runs in a fresh process. Input uses `u32` endpoint pairs;
generation is excluded from latency; peak RSS includes input and graph
construction. petgraph preallocates capacity; its shortest path uses BFS over
petgraph's neighbors. Traversal order can differ; shortest-path lengths are
checked for agreement.

Reproduce yourself:

```sh
uv run benches/compare_topology.py --nodes 20000000 40000000 100000000 --runs 3 --svg benches/topology-benchmark.svg
```

Use `--nodes` for smaller graphs and `--shape chain` for a chain.
