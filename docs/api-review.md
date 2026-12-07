> Historical review: the graph-local ID migration supersedes the ID recommendations below.

# Public API review

This review records proposals made before the expression DSL was removed.
`DslKernel`, `DslExpr`, Python `Kernel`, `col`, `lit`, and inline expression
search arguments are no longer supported. Python search requires a registered
native kernel; Rust search accepts native or columnar kernels.

Build topology, attach payloads, and search with a kernel and options. A
materialized graph can own its payloads or load them through a provider.
An implicit graph supplies adjacency on demand. Both can use a typed
Rust kernel. The DSL and Python plugins are two ways to supply search
logic.

## Rust

| Surface | Decision | Direction |
| --- | --- | --- |
| `Graph::from_parts`, `from_arrow`, `from_parquet`, `from_parquet_lazy` | Consolidated | `from_parts` accepts topology-only or typed rows; the storage-specific graph types retain their search interfaces. |
| `Graph`, `with_store`, `GraphStore` | Keep | One graph exposes topology algorithms across columnar and typed payloads. `GraphStore` supplies typed payloads and optional adjacency for lazy and implicit graphs. |
| `native::GraphStore`, `OutgoingEdge` | Keep as an extension | Implement adjacency and typed payload access. Start ID resolution and external labels have defaults now. Aim for one adjacency access method that preserves direct CSR reads and lets streams resume partway through a node. Keep prefetch and dense counts optional. |
| `GraphId`, `NodeIndex`, `EdgeIndex`, counts and ID translation | Consolidated | One graph ID type supports borrowed and owned strings; graph-local indexes remain available for storage and optimized kernels. Keep arbitrary row lookups available for kernels that join payloads. |
| `bfs`, `dfs`, `ancestors_many`, `descendants_many`, `shortest_path`, degree queries, components | Keep | Each serves a distinct topology query. `reachable_nodes` was an alias for unrestricted BFS and is gone. |
| Numeric topology variants | Simplified | Keep the single-query numeric fast paths used by Python. The specialized `bfs_many_u64` and `shortest_paths_u64` APIs and their separate scratch traversal implementations have been retired; repeated individual queries no longer reuse scratch space. |
| `search`, `search_first`, `search_batches`, `SearchOptions`, `TraversalStrategy` | Keep | Eager results, deterministic first match, and pull-based batches each have distinct semantics. Reuse the options and result contracts across graph sources. Keep the stream's `stats()` and early `close()`. |
| `Kernel`, `SearchKernel`, `TypedKernel`, contexts and `Transition` | Partly consolidated | `Kernel` is the Rust typed contract and `TypedKernel` adds column projections for Python. Columnar plugin kernels still use a separate contract and the sealed `SearchKernel` dispatcher. Preserve static dispatch, prebound columns, and borrowed payloads when consolidating these. |
| `DslKernel`, `DslExpr`, `Value`, `StateRow` | Keep | Keep the expression operators and native construction. The separate `Scalar` type is removed. Prefer one literal constructor after its conversions cover the current typed helpers. |
| `ArrowRow`, `ArrowStruct`, `ArrowList`, `NodeField`, `EdgeField`, `FieldValue` | Keep at the columnar boundary | Favor bound primitive reads in hot kernels and typed views for nested data. Replace the repeated `src_*`/`dest_*`/`edge_*` getters and overlapping Arrow getters with one set of typed row accessors. Preserve the distinction between absent columns and null values. |
| Path, result, stats, stream, and timeout types | Keep the contracts | Preserve external IDs, payload references, state history, limits, and structured timeouts. Unify stream control and generic result wrappers where their layouts permit it. Move storage-specific counters into diagnostics. |
| `possible_targets`, `TargetCtx`, `TargetOptions`, `Evaluation`, `ReachIndex`, `ReachSpec` | Keep as advanced | Conservative bounds and reusable reachability are useful. Give kernels one target interface. Treat replay, reverse preprocessing, and BFS state retention as expert choices until the benchmarks support choosing them internally. |
| `Graph::cached`, `MemoizableKernel`, `MemoizedKernel`, `MemoOptions`, `search_memoized*` | Retain for now | The worker-local and shared caches provide different performance characteristics. A shared-cache replacement was 18–43% slower on the reconverging workloads. Keep both implementations until they can share an efficient cache. |
| `plugin!`, `typed_plugin!`, plugin registration, `PayloadField` | Consolidate | Keep named registration and projected payload decoding. End with one macro and one factory contract. Treat `RunKernel`, `RunTypedKernel`, boxed runners, registry entries, `inventory`, `TypedSource`, `TypedPayloadCache`, `ParquetPaths`, owned transport results, and batch transport traits as binding internals. Keep manual module registration for extensions that export extra functions. |

## Python

| Surface | Decision | Direction |
| --- | --- | --- |
| `Graph`, `BidirectionalGraph`, table construction, `from_edges`, `from_lazy`, `from_parquet`, `add_*` | Keep graph creation | Keep the simple mutable and bulk paths. Consider one direction option in place of the subclass and an explicit table constructor in place of overloaded initialization. Retain Polars projection and Parquet lazy payloads. |
| `Kernel`, `Graph.search`, `search_first`, `search_batches` | Keep | `search` and `search_first` accept a reusable DSL `Kernel` or a native name now. Retire the inline DSL keywords after documenting object-based searches. Give native kernels a value that owns their name and parameters before removing those keywords. |
| Search options | Keep common settings | Keep starts, depth/path/time limits, BFS/DFS, boolean parallelism, revisits, and optional state history. Move `progress` and the optimization map off the common signature. Retire `columns` with legacy named kernels in favor of declared projections. Named kernel parameters pass through unchanged. |
| Topology queries, counts, `node_id` | Keep | Retain label-aware results and `node_id` while DSL identity predicates use engine IDs. Use `bfs(start)` for the former `reachable_nodes(start)`. |
| `SearchPath`, `SearchResult`, `SearchStats`, `SearchStream` | Keep | Preserve stream iteration, context management and explicit cleanup. Keep result conversion and native marshalling private. |
| `col`, `lit`, `rayon_thread_count`, `plugin.export_api` | Keep | The expression helpers are useful at the top level. Treat worker counts as diagnostics and plugin export as an extension hook. Build the wrapper and plugin against the same binding API. |
| `Traversal`, `search_paths`, string parallel flags, exported table builders and defaults | Removed | Pass search options directly, call `search`, and use a boolean for `parallel`. Table construction helpers and default expressions are internal. |

## Highest-value follow-up

1. Use one typed Rust kernel contract across row providers, bound Arrow,
   implicit graphs, and Python registration. Move column projection and
   result encoding into the adapters.
2. Put memoization and target-aware execution behind the same search
   methods. Keep the optimization implementations that win on the
   native allocation and acceptance workloads.
3. Collapse the Python search signature around a kernel value and shared
   options. Today the inline DSL keywords and named-kernel options are
   still supported.
