# Benchmarks

Below are early benchmarks run on an Apple M3 Max with Rust 1.100.  

### Single-threaded

```sh
uv run benches/compare_topology.py --nodes 1000000 --shape chain branching cyclic hub disconnected --order sorted shuffled --runs 4 --svg benches/topology-benchmark.svg
```

[![rxgraph and petgraph search and build benchmarks](benches/topology-benchmark.svg)](benches/topology-benchmark.svg)

10M-node branching and hub:

```sh
uv run benches/compare_topology.py --nodes 10000000 --shape branching hub --order sorted shuffled --runs 4 --operations build bfs dfs shortest stateful stateful_dfs --svg benches/topology-benchmark-10m.svg
```

![10M-node rxgraph and petgraph search and build benchmarks](benches/topology-benchmark-10m.svg)

### Multi-threaded

Four independent searches run concurrently against one graph, where each search is serial.

```sh
uv run benches/compare_topology.py --nodes 1000000 --shape chain branching cyclic hub disconnected --order sorted shuffled --runs 4 --threads 4 --svg benches/topology-benchmark-parallel.svg
```

![rxgraph and petgraph concurrent search comparison](benches/topology-benchmark-parallel.svg)

```sh
uv run benches/compare_topology.py --nodes 1000000 --shape branching --order sorted shuffled --runs 4 --incoming --operations build
```

| Input    | rxgraph RSS Δ | petgraph RSS Δ | rxgraph setup | petgraph setup |
| -------- | ------------: | -------------: | ------------: | -------------: |
| Sorted   |       60.3 MB |        72.1 MB |       5.25 ms |       0.008 ms |
| Shuffled |       76.3 MB |        72.1 MB |       4.26 ms |       0.011 ms |

*Gray rows measure 512 independent six-hop stateful searches from the same start, petgraph uses custom BFS and DFS implementations.