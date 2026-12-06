# Public API review

Build topology, attach payloads, and search with a kernel and options. A
materialized graph can own its payloads or load them through a provider.
An implicit graph supplies adjacency on demand. Both can use a typed
Rust kernel. The DSL and Python plugins are two ways to supply search
logic.

## Rust

| Surface | Decision | Direction |
| --- | --- | --- |
| `Graph::from_edges`, `from_rows`, `from_arrow`, `from_parquet`, `from_parquet_lazy` | Keep | These cover topology only, native rows, columnar memory, and eager or lazy files. Move `from_parquet_topology` behind the loader and plugin boundary. |
| `Graph`, `PayloadGraph`, `PayloadStore`, `with_payload_store`, `topology()` | Keep | Preserve compact adjacency and pluggable payloads. Retire `with_payloads` once a borrowed-slice provider can reuse the constructor with the same length checks. Treat `InMemoryPayloads`, `ParquetPayloads`, and `PayloadBatch` as provider types. |
| `native::GraphStore`, `OutgoingEdge` | Keep as an extension | Implement adjacency and typed payload access. Start ID resolution and external labels have defaults now. Aim for one adjacency access method that preserves direct CSR reads and lets streams resume partway through a node. Keep prefetch and dense counts optional. |
| `GraphId`, `OwnedGraphId`, `NodeId`, `EdgeId`, counts and ID translation | Keep | External labels and compact graph-local IDs serve different callers. Use consistent ID names across contexts and results. Keep arbitrary row lookups available for kernels that join payloads. |
| `bfs`, `dfs`, `ancestors_many`, `descendants_many`, `shortest_path`, degree queries, components | Keep | Each serves a distinct topology query. `reachable_nodes` was an alias for unrestricted BFS and is gone. |
| Numeric topology variants | Retire from the public API after a replacement | Keep numeric fast paths behind the Python boundary. Replace `bfs_many_u64` and `shortest_paths_u64` with batch APIs only if they preserve scratch reuse and compact integer output where needed. |
| `search`, `search_first`, `search_batches`, `SearchOptions`, `TraversalStrategy` | Keep | Eager results, deterministic first match, and pull-based batches each have distinct semantics. Reuse the options and result contracts across graph sources. Keep the stream's `stats()` and early `close()`. |
| `native::Kernel`, `Kernel`, `SearchKernel`, `TypedKernel`, contexts and `Transition` | Consolidate | Make `native::Kernel` the primary Rust contract. Wrap bound Arrow columns as a payload view and keep projection/decoding in the plugin adapter. Retire the separate Arrow kernel trait and the sealed `SearchKernel` dispatcher after migrating their callers. Preserve static dispatch, prebound columns, and borrowed payloads. |
| `DslKernel`, `DslExpr`, `Value`, `StateRow` | Keep | Keep the actual expression operators and native construction. Internalize Polars JSON parsing and the separate `Scalar` type. Prefer one literal constructor after its conversions cover the current typed helpers. |
| `ArrowRow`, `ArrowStruct`, `ArrowList`, `NodeField`, `EdgeField`, `FieldValue` | Keep at the columnar boundary | Favor bound primitive reads in hot kernels and typed views for nested data. Replace the repeated `src_*`/`dest_*`/`edge_*` getters and overlapping Arrow getters with one set of typed row accessors. Preserve the distinction between absent columns and null values. |
| Path, result, stats, stream, and timeout types | Keep the contracts | Preserve external IDs, payload references, state history, limits, and structured timeouts. Unify stream control and generic result wrappers where their layouts permit it. Move storage-specific counters into diagnostics. |
| `possible_targets`, `TargetCtx`, `TargetOptions`, `Evaluation`, `ReachIndex`, `ReachSpec` | Keep as advanced | Conservative bounds and reusable reachability are useful. Give kernels one target interface. Treat replay, reverse preprocessing, and BFS state retention as expert choices until the benchmarks support choosing them internally. |
| `Graph::cached`, `MemoizableKernel`, `MemoizedKernel`, `MemoOptions`, `search_memoized*` | Consolidate, then retire entry points | Move general-purpose derived data caching out of the core surface. Keep deterministic transition caching behind one opt-in kernel capability and the ordinary search methods. Compare the shared and worker-local caches before choosing an implementation. |
| `plugin!`, `typed_plugin!`, plugin registration, `PayloadField` | Consolidate | Keep named registration and projected payload decoding. End with one macro and one factory contract. Treat `RunKernel`, `RunTypedKernel`, boxed runners, registry entries, `inventory`, `TypedSource`, `TypedPayloadCache`, `ParquetPaths`, owned transport results, and batch transport traits as binding internals. Keep manual module registration for extensions that export extra functions. |

## Python

| Surface | Decision | Direction |
| --- | --- | --- |
| `Graph`, `DiGraph`, table construction, `from_edges`, `from_lazy`, `from_parquet`, `add_*` | Keep graph creation | Keep the simple mutable and bulk paths. Consider one direction option in place of the subclass and an explicit table constructor in place of overloaded initialization. Retain Polars projection and Parquet lazy payloads. |
| `Kernel`, `Graph.search`, `search_first`, `search_batches` | Keep | `search` and `search_first` accept a reusable DSL `Kernel` or a native name now. Retire the inline DSL keywords after documenting object-based searches. Give native kernels a value that owns their name and parameters before removing those keywords. |
| Search options | Keep common settings | Keep starts, depth/path/time limits, BFS/DFS, boolean parallelism, revisits, and optional state history. Move `progress` and the optimization map off the common signature. Retire `columns` with legacy named kernels in favor of declared projections. Remove implicit parameter-label translation when kernels can declare which arguments are IDs. |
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
