//! High-level graph API.
//!
//! [`Graph`] owns validated Arrow node/edge tables plus compact CSR adjacency.
//! Node and edge IDs are graph-local row positions. CSR adjacency uses compact
//! `u32` indexes; non-topology columns remain in Arrow for kernel reads.
//!
//! The methods here are for topology-only queries: BFS/DFS reachability,
//! shortest path, degrees, and weakly connected components. Stateful path
//! enumeration lives in [`Graph::search`](Self::search), implemented by the
//! traversal module.

#[cfg(feature = "algorithms")]
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::{fmt, result::Result};
use std::{path::PathBuf, sync::Arc};

#[cfg(all(feature = "algorithms", any(feature = "python", test)))]
use anyhow::Context;
use anyhow::anyhow;
use arrow::record_batch::RecordBatch;

use crate::{
    graph::{EdgeId, EdgeIndex, NodeId, NodeIndex, repo::Repo},
    traversal::{ParquetPaths, read_parquet_tables, read_parquet_topology},
};

pub struct Graph<T = ()> {
    pub(crate) repo: Arc<Repo>,
    pub(crate) data: T,
}

#[cfg(feature = "algorithms")]
#[derive(Debug, Default)]
pub(super) struct ShortestScratch {
    parents: Vec<NodeIndex>,
    frontier: Vec<NodeIndex>,
}

#[cfg(feature = "algorithms")]
pub(super) const SHORTEST_SHARDS: usize = 16;
#[cfg(feature = "algorithms")]
static NEXT_SHORTEST_SHARD: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "algorithms")]
thread_local! {
    static SHORTEST_SHARD: usize = NEXT_SHORTEST_SHARD.fetch_add(1, Ordering::Relaxed) % SHORTEST_SHARDS;
}

// Independent shards avoid contention and cache-line sharing between workers.
#[cfg(feature = "algorithms")]
#[derive(Debug, Default)]
#[repr(align(64))]
pub(super) struct ShortestPool(pub(super) Mutex<Vec<ShortestScratch>>);

/// A node and its payload, returned by [`Graph::nodes`].
#[derive(Debug, Clone, PartialEq)]
pub struct Node<P> {
    /// Node ID.
    pub id: NodeId,
    /// Node payload.
    pub payload: P,
}

/// An edge and its payload, returned by [`Graph::edges`].
#[derive(Debug, Clone, PartialEq)]
pub struct Edge<P> {
    /// Edge ID.
    pub id: EdgeId,
    /// Source node ID.
    pub source: NodeId,
    /// Destination node ID.
    pub destination: NodeId,
    /// Edge payload.
    pub payload: P,
}

/// A neighboring node and the edge connecting it to the queried node.
#[derive(Debug, Clone, PartialEq)]
pub struct Neighbor<N, E> {
    /// Destination for outgoing edges, or source for incoming edges.
    pub node: Node<N>,
    /// The directed edge connecting the two nodes.
    pub edge: Edge<E>,
}

impl<P: fmt::Debug> fmt::Display for Node<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Node(id={}, payload={:?})", self.id, self.payload)
    }
}

impl<P: fmt::Debug> fmt::Display for Edge<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Edge(id={}, source={}, destination={}, payload={:?})",
            self.id, self.source, self.destination, self.payload
        )
    }
}

impl<T> fmt::Debug for Graph<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graph")
            .field("node_count", &self.node_count())
            .field("edge_count", &self.edge_count())
            .finish()
    }
}

impl<T> Graph<T> {
    /// Returns graph-local derived data for `(T, key)`, computing it on first use.
    ///
    /// Calls for the same key and type share one successful initialization;
    /// callers on other threads wait for the in-progress initializer. Errors
    /// are not cached and a later call may retry. Errors are shared through a
    /// wrapper; inspect the source chain to access the original error type.
    /// Initializers for different keys can run independently. Do not
    /// recursively initialize the same key.
    ///
    /// Entries persist for this graph's topology lifetime. Include payload
    /// versions, projection fields,
    /// and any other dependencies in `key` to avoid reusing stale data.
    pub fn cached<V: Send + Sync + 'static>(
        &self,
        key: &str,
        init: impl FnOnce() -> Result<V, crate::GraphError>,
    ) -> Result<Arc<V>, crate::GraphError> {
        self.repo
            .derived_cache
            .get(key, || init().map_err(Into::into))
            .map_err(Into::into)
    }
}

/// Controls graph construction.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuildOptions {
    /// Reduce peak memory for shuffled edges at the cost of build speed.
    pub low_memory: bool,
}

/// Input rows accepted by [`Graph::from_parts`].
#[doc(hidden)]
pub trait GraphRows<E>: Sized {
    /// Graph produced for these row types.
    type Output;
    #[doc(hidden)]
    type Node;
    #[doc(hidden)]
    type Edge;
    /// Build the graph from its node and edge rows.
    fn build(
        nodes: impl IntoIterator<Item = Self>,
        edges: impl IntoIterator<Item = E>,
    ) -> Result<Self::Output, crate::GraphError>;

    /// Build with options. Custom row implementations may override this method;
    /// the default delegates to `build` only for default options.
    fn build_with_options(
        nodes: impl IntoIterator<Item = Self>,
        edges: impl IntoIterator<Item = E>,
        options: BuildOptions,
    ) -> Result<Self::Output, crate::GraphError> {
        if options.low_memory {
            Err(crate::GraphError::message(
                "low-memory construction is unsupported by this row type",
            ))
        } else {
            Self::build(nodes, edges)
        }
    }
}

impl<I: Into<NodeId>> GraphRows<(I, I)> for () {
    type Output = Graph;
    type Node = ();
    type Edge = ();

    fn build(
        nodes: impl IntoIterator<Item = ()>,
        edges: impl IntoIterator<Item = (I, I)>,
    ) -> Result<Self::Output, crate::GraphError> {
        Self::build_with_options(nodes, edges, BuildOptions::default())
    }

    fn build_with_options(
        nodes: impl IntoIterator<Item = ()>,
        edges: impl IntoIterator<Item = (I, I)>,
        options: BuildOptions,
    ) -> Result<Self::Output, crate::GraphError> {
        Graph::from_topology_with_options(
            nodes.into_iter().enumerate().map(|(id, ())| NodeId(id)),
            edges
                .into_iter()
                .enumerate()
                .map(|(id, (src, dest))| (NodeId(id), src.into(), dest.into())),
            options,
        )
    }
}

impl<I: Into<NodeId>, N, E> GraphRows<(I, I, E)> for N {
    type Output = Graph<crate::native::Native<'static, crate::native::InMemoryPayloads<N, E>>>;
    type Node = N;
    type Edge = E;

    fn build(
        nodes: impl IntoIterator<Item = N>,
        edges: impl IntoIterator<Item = (I, I, E)>,
    ) -> Result<Self::Output, crate::GraphError> {
        Self::build_with_options(nodes, edges, BuildOptions::default())
    }

    fn build_with_options(
        nodes: impl IntoIterator<Item = N>,
        edges: impl IntoIterator<Item = (I, I, E)>,
        options: BuildOptions,
    ) -> Result<Self::Output, crate::GraphError> {
        Graph::from_parts_typed_with_options(nodes, edges, options)
    }
}

impl Graph {
    /// Build a graph whose node and edge IDs are their positions in the input.
    ///
    /// Use unit node rows and `(source, destination)` edges for topology only,
    /// or node payloads and `(source, destination, payload)` edges for a typed graph.
    ///
    /// ```
    /// use rxgraph::{Graph, NodeId};
    /// let topology = Graph::from_parts([(), ()], [(NodeId(0), NodeId(1))])?;
    /// # #[cfg(feature = "algorithms")]
    /// assert_eq!(topology.shortest_path(NodeId(0), NodeId(1))?, Some(vec![NodeId(0), NodeId(1)]));
    /// let typed = Graph::from_parts([10, 20], [(NodeId(0), NodeId(1), 5)])?;
    /// assert_eq!(*typed.nodes().next().unwrap().payload, 10);
    /// # Ok::<(), rxgraph::GraphError>(())
    /// ```
    pub fn from_parts<N, E>(
        nodes: impl IntoIterator<Item = N>,
        edges: impl IntoIterator<Item = E>,
    ) -> Result<N::Output, crate::GraphError>
    where
        N: GraphRows<E>,
    {
        N::build(nodes, edges)
    }

    /// Build a graph with explicit construction options.
    ///
    /// ```
    /// use rxgraph::{BuildOptions, Graph};
    /// let graph = Graph::from_parts_with_options(
    ///     [(), ()],
    ///     [(0_usize, 1_usize)],
    ///     BuildOptions { low_memory: true },
    /// )?;
    /// assert_eq!(graph.edge_count(), 1);
    /// # Ok::<(), rxgraph::GraphError>(())
    /// ```
    pub fn from_parts_with_options<N, E>(
        nodes: impl IntoIterator<Item = N>,
        edges: impl IntoIterator<Item = E>,
        options: BuildOptions,
    ) -> Result<N::Output, crate::GraphError>
    where
        N: GraphRows<E>,
    {
        N::build_with_options(nodes, edges, options)
    }

    pub(crate) fn from_topology_internal<I: Into<NodeId>>(
        nodes: impl IntoIterator<Item = I>,
        edges: impl IntoIterator<Item = (I, I, I)>,
    ) -> Result<Self, crate::GraphError> {
        Self::from_topology_with_options(nodes, edges, BuildOptions::default())
    }

    pub(crate) fn from_topology_with_options<I: Into<NodeId>>(
        nodes: impl IntoIterator<Item = I>,
        edges: impl IntoIterator<Item = (I, I, I)>,
        options: BuildOptions,
    ) -> Result<Self, crate::GraphError> {
        Ok(Self {
            repo: Arc::new(
                Repo::from_edges(nodes, edges, options)
                    .map_err(crate::GraphError::invalid_input)?,
            ),
            data: (),
        })
    }

    /// Builds a graph from Arrow node and edge tables.
    ///
    /// Required columns:
    ///
    /// - nodes: `id`
    /// - edges: `id`, `src`, `dest`
    ///
    /// Identity columns must be `UInt64` graph-local row IDs.
    /// Additional columns remain available to kernel access.
    pub fn from_arrow(nodes: RecordBatch, edges: RecordBatch) -> Result<Self, crate::GraphError> {
        Ok(Self {
            repo: Arc::new(
                Repo::from_tables(nodes, edges).map_err(crate::GraphError::invalid_input)?,
            ),
            data: (),
        })
    }

    /// Build an Arrow-backed graph with explicit construction options.
    pub fn from_arrow_with_options(
        nodes: RecordBatch,
        edges: RecordBatch,
        options: BuildOptions,
    ) -> Result<Self, crate::GraphError> {
        Ok(Self {
            repo: Arc::new(
                Repo::from_tables_with_options(nodes, edges, options)
                    .map_err(crate::GraphError::invalid_input)?,
            ),
            data: (),
        })
    }

    /// Builds a graph topology from Parquet files.
    ///
    /// Only node `id` and edge `id`/`src_id`/`dest_id` (or legacy
    /// `src`/`dest`) are read. Payload loading is controlled by the caller.
    pub fn from_parquet_topology(
        nodes: PathBuf,
        edges: PathBuf,
    ) -> Result<Self, crate::GraphError> {
        let (nodes, edges) = read_parquet_topology(&ParquetPaths { nodes, edges })?;
        Self::from_arrow(nodes, edges)
    }

    /// Builds a graph from Parquet files, eagerly reading topology and payloads.
    pub fn from_parquet(nodes: PathBuf, edges: PathBuf) -> Result<Self, crate::GraphError> {
        let (nodes, edges) = read_parquet_tables(&ParquetPaths { nodes, edges })?;
        Self::from_arrow(nodes, edges)
    }
}

impl<T> Graph<T> {
    pub(crate) fn node_payloads(&self) -> &RecordBatch {
        self.repo.node_batch()
    }

    pub(crate) fn edge_payloads(&self) -> &RecordBatch {
        self.repo.edge_batch()
    }

    /// Number of node rows.
    pub fn node_count(&self) -> usize {
        self.repo.node_count()
    }

    /// Number of edge rows.
    pub fn edge_count(&self) -> usize {
        self.repo.edge_count()
    }

    /// Topology-only breadth-first traversal from a node ID.
    #[cfg(feature = "algorithms")]
    pub fn bfs(
        &self,
        start: impl Into<NodeId>,
        max_depth: Option<usize>,
    ) -> Result<Vec<NodeId>, crate::GraphError> {
        let start = start.into();
        let start = self.required_internal_node(start)?;
        Ok(self
            .repo
            .external_nodes(self.walk_breadth_first(start, max_depth)))
    }

    /// Breadth-first traversal, calling `visit` for each newly discovered node.
    /// The callback receives the edge's graph-local IDs and destination depth.
    /// Nodes are visited once globally; the starting node has no incoming callback.
    #[cfg(feature = "algorithms")]
    pub(crate) fn bfs_observe(
        &self,
        start: impl Into<NodeId>,
        max_depth: Option<usize>,
        visit: impl FnMut(crate::traversal::Candidate) -> bool,
    ) -> Result<Vec<NodeId>, crate::GraphError> {
        self.bfs_observe_inner::<true>(start, max_depth, visit)
    }

    #[cfg(feature = "algorithms")]
    fn bfs_observe_inner<const COLLECT: bool>(
        &self,
        start: impl Into<NodeId>,
        max_depth: Option<usize>,
        mut visit: impl FnMut(crate::traversal::Candidate) -> bool,
    ) -> Result<Vec<NodeId>, crate::GraphError> {
        let start = start.into();
        let start = self.required_internal_node(start)?;
        let mut seen = vec![false; self.node_count()];
        let mut queue = vec![(start, 0usize)];
        let mut index = 0;
        seen[usize::from(start)] = true;
        'traversal: while let Some(&(node, depth)) = queue.get(index) {
            index += 1;
            if max_depth.is_some_and(|limit| depth >= limit) {
                continue;
            }
            for (edge, dest) in self.repo.outgoing(node) {
                if !seen[usize::from(dest)] {
                    seen[usize::from(dest)] = true;
                    let stop = visit(crate::traversal::Candidate {
                        src: node,
                        edge,
                        dest,
                        depth: depth + 1,
                    });
                    queue.push((dest, depth + 1));
                    if stop {
                        break 'traversal;
                    }
                }
            }
        }
        if COLLECT {
            Ok(queue
                .into_iter()
                .map(|(node, _)| self.external_node(node))
                .collect())
        } else {
            Ok(Vec::new())
        }
    }

    #[cfg(feature = "algorithms")]
    pub(crate) fn find_observe(
        &self,
        start: NodeId,
        max_depth: Option<usize>,
        depth_first: bool,
        mut matches: impl FnMut(NodeId) -> Result<bool, crate::GraphError>,
    ) -> Result<Option<NodeId>, crate::GraphError> {
        self.required_internal_node(start)?;
        if matches(start)? {
            return Ok(Some(start));
        }
        let mut found = None;
        let mut visit = |candidate: crate::traversal::Candidate| {
            let node = self.external_node(candidate.dest);
            match matches(node) {
                Ok(false) => false,
                Ok(true) => {
                    found = Some(Ok(node));
                    true
                }
                Err(error) => {
                    found = Some(Err(error));
                    true
                }
            }
        };
        if depth_first {
            self.dfs_observe_inner::<false>(start, max_depth, &mut visit)?;
        } else {
            self.bfs_observe_inner::<false>(start, max_depth, &mut visit)?;
        }
        found.transpose()
    }

    /// Fast breadth-first traversal for integer-ID graphs.
    ///
    /// Returns `Ok(None)` when the graph uses string IDs or `start` is missing.
    #[cfg(feature = "python")]
    pub(crate) fn bfs_u64(
        &self,
        start: u64,
        max_depth: Option<usize>,
    ) -> Result<Option<Vec<u64>>, crate::GraphError> {
        let Some(start) = self.repo.internal_node_u64(start) else {
            return Ok(None);
        };
        self.materialize_nodes_u64(self.walk_breadth_first(start, max_depth))
    }

    /// Topology-only depth-first traversal from a node ID.
    #[cfg(feature = "algorithms")]
    pub fn dfs(
        &self,
        start: impl Into<NodeId>,
        max_depth: Option<usize>,
    ) -> Result<Vec<NodeId>, crate::GraphError> {
        let start = start.into();
        let start = self.required_internal_node(start)?;
        Ok(self
            .repo
            .external_nodes(self.walk_depth_first(start, max_depth)))
    }

    /// Depth-first traversal, calling `visit` for each newly discovered node.
    /// The callback receives the edge's graph-local IDs and destination depth.
    /// Nodes are visited once globally; the starting node has no incoming callback.
    #[cfg(feature = "algorithms")]
    pub(crate) fn dfs_observe(
        &self,
        start: impl Into<NodeId>,
        max_depth: Option<usize>,
        visit: impl FnMut(crate::traversal::Candidate) -> bool,
    ) -> Result<Vec<NodeId>, crate::GraphError> {
        self.dfs_observe_inner::<true>(start, max_depth, visit)
    }

    #[cfg(feature = "algorithms")]
    fn dfs_observe_inner<const COLLECT: bool>(
        &self,
        start: impl Into<NodeId>,
        max_depth: Option<usize>,
        mut visit: impl FnMut(crate::traversal::Candidate) -> bool,
    ) -> Result<Vec<NodeId>, crate::GraphError> {
        let start = start.into();
        let start = self.required_internal_node(start)?;
        let mut seen = vec![false; self.node_count()];
        let mut stack = vec![(start, 0usize, None)];
        let mut order = Vec::new();
        while let Some((node, depth, incoming)) = stack.pop() {
            if seen[usize::from(node)] {
                continue;
            }
            seen[usize::from(node)] = true;
            let stop = if let Some((src, edge)) = incoming {
                visit(crate::traversal::Candidate {
                    src,
                    edge,
                    dest: node,
                    depth,
                })
            } else {
                false
            };
            if COLLECT {
                order.push(self.external_node(node));
            }
            if stop {
                break;
            }
            if max_depth.is_some_and(|limit| depth >= limit) {
                continue;
            }
            let (edges, dests) = self.repo.outgoing_slice(node);
            for (&edge, &dest) in edges.iter().zip(dests).rev() {
                if !seen[usize::from(dest)] {
                    stack.push((dest, depth + 1, Some((node, edge))));
                }
            }
        }
        Ok(order)
    }

    /// Fast depth-first traversal for integer-ID graphs.
    ///
    /// Returns `Ok(None)` when the graph uses string IDs or `start` is missing.
    #[cfg(feature = "python")]
    pub(crate) fn dfs_u64(
        &self,
        start: u64,
        max_depth: Option<usize>,
    ) -> Result<Option<Vec<u64>>, crate::GraphError> {
        let Some(start) = self.repo.internal_node_u64(start) else {
            return Ok(None);
        };
        self.materialize_nodes_u64(self.walk_depth_first(start, max_depth))
    }

    /// Nodes that can reach any target, in multi-source BFS order.
    ///
    /// Targets are excluded, even when reachable through a cycle. Duplicate
    /// targets are ignored; missing targets return an error. Uses the cached
    /// incoming CSR without constructing a reversed graph.
    #[cfg(feature = "algorithms")]
    pub fn ancestors_many<I: Clone + Into<NodeId>>(
        &self,
        targets: &[I],
    ) -> Result<Vec<NodeId>, crate::GraphError> {
        let targets = targets
            .iter()
            .map(|target| self.required_internal_node(target.clone().into()))
            .collect::<Result<Vec<_>, crate::GraphError>>()?;
        Ok(self
            .walk_many(targets, true)
            .into_iter()
            .map(|node| self.external_node(node))
            .collect())
    }

    /// Integer-ID variant of [`Self::ancestors_many`].
    ///
    /// Returns `Ok(None)` for string-ID graphs or if any target is missing.
    #[cfg(any(feature = "python", test))]
    #[cfg(feature = "algorithms")]
    pub(crate) fn ancestors_many_u64(
        &self,
        targets: &[u64],
    ) -> Result<Option<Vec<u64>>, crate::GraphError> {
        if !self.repo.has_u64_ids() {
            return Ok(None);
        }
        let Some(targets) = targets
            .iter()
            .map(|&target| self.repo.internal_node_u64(target))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        self.materialize_nodes_u64(self.walk_many(targets, true))
    }

    /// Nodes reachable from any source, in multi-source BFS order.
    ///
    /// Sources are excluded, even when reachable through a cycle. Duplicate
    /// sources are ignored; missing sources return an error. Uses outgoing CSR.
    #[cfg(feature = "algorithms")]
    pub fn descendants_many<I: Clone + Into<NodeId>>(
        &self,
        sources: &[I],
    ) -> Result<Vec<NodeId>, crate::GraphError> {
        let sources = sources
            .iter()
            .map(|source| self.required_internal_node(source.clone().into()))
            .collect::<Result<Vec<_>, crate::GraphError>>()?;
        Ok(self
            .walk_many(sources, false)
            .into_iter()
            .map(|node| self.external_node(node))
            .collect())
    }

    /// Integer-ID variant of [`Self::descendants_many`].
    ///
    /// Returns `Ok(None)` for string-ID graphs or if any source is missing.
    #[cfg(any(feature = "python", test))]
    #[cfg(feature = "algorithms")]
    pub(crate) fn descendants_many_u64(
        &self,
        sources: &[u64],
    ) -> Result<Option<Vec<u64>>, crate::GraphError> {
        if !self.repo.has_u64_ids() {
            return Ok(None);
        }
        let Some(sources) = sources
            .iter()
            .map(|&source| self.repo.internal_node_u64(source))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        self.materialize_nodes_u64(self.walk_many(sources, false))
    }

    /// Shortest unweighted directed path between two node IDs.
    #[cfg(feature = "algorithms")]
    pub fn shortest_path(
        &self,
        source: impl Into<NodeId>,
        target: impl Into<NodeId>,
    ) -> Result<Option<Vec<NodeId>>, crate::GraphError> {
        let source = source.into();
        let target = target.into();
        let source = self.required_internal_node(source)?;
        let target = self.required_internal_node(target)?;

        if source == target {
            return Ok(Some(vec![self.external_node(source)]));
        }

        let neighbors = self.repo.outgoing_dests(source);
        if neighbors.is_empty() {
            return Ok(None);
        }
        if let Some(via) = self.short_path_via(source, target, neighbors) {
            return Ok(Some(if via == source {
                vec![self.external_node(source), self.external_node(target)]
            } else {
                vec![
                    self.external_node(source),
                    self.external_node(via),
                    self.external_node(target),
                ]
            }));
        }

        Ok(self.shortest_with_scratch(source, target).map(|path| {
            path.into_iter()
                .map(|node| self.external_node(node))
                .collect()
        }))
    }

    /// Fast shortest-path query for integer-ID graphs.
    ///
    /// Returns `Ok(None)` when either endpoint is missing or the graph uses
    /// string IDs. Returns `Ok(Some(None))` when both endpoints exist but no
    /// directed path connects them.
    #[cfg(feature = "python")]
    pub(crate) fn shortest_path_u64(
        &self,
        source: u64,
        target: u64,
    ) -> Result<Option<Option<Vec<u64>>>, crate::GraphError> {
        let source_external = source;
        let target_external = target;
        let Some(source) = self.repo.internal_node_u64(source) else {
            return Ok(None);
        };
        let Some(target) = self.repo.internal_node_u64(target) else {
            return Ok(None);
        };

        if source == target {
            return Ok(Some(Some(vec![source_external])));
        }

        let neighbors = self.repo.outgoing_dests(source);
        if neighbors.is_empty() {
            return Ok(Some(None));
        }
        if let Some(via) = self.short_path_via(source, target, neighbors) {
            return Ok(Some(Some(if via == source {
                vec![source_external, target_external]
            } else {
                vec![
                    source_external,
                    self.repo
                        .external_node_u64(via)
                        .context("internal node must map to u64 id")?,
                    target_external,
                ]
            })));
        }

        Ok(Some(
            self.shortest_with_scratch(source, target)
                .map(|path| path.into_iter().map(u64::from).collect()),
        ))
    }

    #[cfg(feature = "algorithms")]
    fn shortest_with_scratch(
        &self,
        source: NodeIndex,
        target: NodeIndex,
    ) -> Option<Vec<NodeIndex>> {
        let pools = self
            .repo
            .shortest_scratch
            .get_or_init(|| Box::new(std::array::from_fn(|_| ShortestPool::default())));
        let shard = SHORTEST_SHARD.with(|&shard| shard);
        let pool = &pools[shard].0;
        let mut scratch = pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default();
        scratch.parents.resize(self.node_count(), NodeIndex::MAX);
        scratch.frontier.clear();
        scratch.frontier.push(source);
        scratch.parents[usize::from(source)] = source;
        let mut head = 0;
        let mut result = None;
        while let Some(&node) = scratch.frontier.get(head) {
            head += 1;
            for &dest in self.repo.outgoing_dests(node) {
                let index = usize::from(dest);
                if scratch.parents[index] != NodeIndex::MAX {
                    continue;
                }
                scratch.parents[index] = node;
                scratch.frontier.push(dest);
                if dest == target {
                    let mut path = vec![dest];
                    let mut current = dest;
                    while current != source {
                        current = scratch.parents[usize::from(current)];
                        path.push(current);
                    }
                    path.reverse();
                    result = Some(path);
                    break;
                }
            }
            if result.is_some() {
                break;
            }
        }
        for index in 0..scratch.frontier.len() {
            let node = scratch.frontier[index];
            scratch.parents[usize::from(node)] = NodeIndex::MAX;
        }
        pool.lock().unwrap_or_else(|e| e.into_inner()).push(scratch);
        result
    }

    // Probe bounded work before allocating graph-sized BFS arrays. A direct
    // edge always takes precedence over a two-hop path, even with self loops
    // or duplicate neighbors. `source` denotes a direct edge.
    #[cfg(feature = "algorithms")]
    fn short_path_via(
        &self,
        source: NodeIndex,
        target: NodeIndex,
        neighbors: &[NodeIndex],
    ) -> Option<NodeIndex> {
        const DIRECT_PROBE: usize = 16;
        const SECOND_HOP_PROBE: usize = 64;

        if self.repo.contains_direct_edge(source, target, neighbors) {
            return Some(source);
        }
        if neighbors.len() > DIRECT_PROBE {
            return None;
        }
        let mut remaining = SECOND_HOP_PROBE;
        for &via in neighbors {
            if via == source {
                continue;
            }
            for &next in self.repo.outgoing_dests(via) {
                if remaining == 0 {
                    return None;
                }
                remaining -= 1;
                if next == target {
                    return Some(via);
                }
            }
        }
        None
    }

    /// Out-degree for each node, paired with its graph ID in node order.
    pub fn out_degrees(&self) -> impl ExactSizeIterator<Item = (NodeId, usize)> + '_ {
        self.degrees_with_ids(self.repo.out_degrees())
    }

    /// In-degree for each node, paired with its graph ID in node order.
    pub fn in_degrees(&self) -> impl ExactSizeIterator<Item = (NodeId, usize)> + '_ {
        self.degrees_with_ids(self.repo.in_degrees())
    }

    /// In-degree plus out-degree for each node, paired with its graph ID in node order.
    pub fn degrees(&self) -> impl ExactSizeIterator<Item = (NodeId, usize)> + '_ {
        self.degrees_with_ids(self.repo.degrees())
    }

    fn degrees_with_ids(
        &self,
        degrees: Vec<usize>,
    ) -> impl ExactSizeIterator<Item = (NodeId, usize)> + '_ {
        degrees
            .into_iter()
            .enumerate()
            .map(|(index, degree)| (self.external_node(NodeIndex(index as u32)), degree))
    }

    /// Weakly connected components, materialized as graph-local node IDs.
    #[cfg(feature = "algorithms")]
    pub fn weakly_connected_components(&self) -> Vec<Vec<NodeId>> {
        let mut visited = vec![0u8; self.node_count()];
        let mut components = Vec::new();
        // Reused across components to reduce allocations.
        let mut frontier = Vec::new();

        for start in 0..self.node_count() {
            if visited[start] != 0 {
                continue;
            }

            let mut component = Vec::new();
            frontier.clear();
            frontier.push(NodeIndex(start as u32));
            let mut head = 0;
            visited[start] = 1;

            while let Some(&node) = frontier.get(head) {
                head += 1;
                component.push(self.external_node(node));

                for (_, dest) in self.repo.outgoing(node) {
                    if visited[usize::from(dest)] == 0 {
                        visited[usize::from(dest)] = 1;
                        frontier.push(dest);
                    }
                }

                for src in self.repo.incoming(node) {
                    if visited[usize::from(src)] == 0 {
                        visited[usize::from(src)] = 1;
                        frontier.push(src);
                    }
                }
            }

            components.push(component);
        }

        components
    }

    /// Fast weak-component query for integer-ID graphs.
    ///
    /// Returns `None` for string-ID graphs.
    #[cfg(feature = "python")]
    pub(crate) fn weakly_connected_components_u64(&self) -> Option<Vec<Vec<u64>>> {
        let mut visited = vec![0u8; self.node_count()];
        let mut components = Vec::new();
        // Reused across components to reduce allocations.
        let mut frontier = Vec::new();

        for start in 0..self.node_count() {
            if visited[start] != 0 {
                continue;
            }

            let mut component = Vec::new();
            frontier.clear();
            frontier.push(NodeIndex(start as u32));
            let mut head = 0;
            visited[start] = 1;

            while let Some(&node) = frontier.get(head) {
                head += 1;
                component.push(if self.repo.is_contiguous_u64() {
                    u64::from(node)
                } else {
                    self.repo.external_node_u64(node)?
                });

                let dests = self.repo.outgoing_dests(node);
                for &dest in dests {
                    if visited[usize::from(dest)] == 0 {
                        visited[usize::from(dest)] = 1;
                        frontier.push(dest);
                    }
                }

                for src in self.repo.incoming(node) {
                    if visited[usize::from(src)] == 0 {
                        visited[usize::from(src)] = 1;
                        frontier.push(src);
                    }
                }
            }

            components.push(component);
        }

        Some(components)
    }

    pub(crate) fn resolve_node(&self, node: NodeId) -> Option<NodeIndex> {
        self.repo.internal_node(node)
    }

    pub(crate) fn resolve_edge(&self, edge: EdgeId) -> Option<EdgeIndex> {
        self.repo.internal_edge(edge)
    }

    pub(crate) fn required_internal_node(
        &self,
        node: NodeId,
    ) -> Result<NodeIndex, crate::GraphError> {
        self.resolve_node(node)
            .ok_or_else(|| anyhow!("node id {node} is not present in the graph").into())
    }

    fn external_node(&self, node: NodeIndex) -> NodeId {
        self.repo
            .external_node(node)
            .expect("node index must be in range")
    }

    #[cfg(any(feature = "python", test))]
    #[cfg(feature = "algorithms")]
    fn materialize_nodes_u64(
        &self,
        nodes: Vec<NodeIndex>,
    ) -> Result<Option<Vec<u64>>, crate::GraphError> {
        self.materialize_nodes_u64_slice(&nodes).map(Some)
    }

    #[cfg(any(feature = "python", test))]
    #[cfg(feature = "algorithms")]
    fn materialize_nodes_u64_slice(
        &self,
        nodes: &[NodeIndex],
    ) -> Result<Vec<u64>, crate::GraphError> {
        nodes
            .iter()
            .map(|&node| self.node_to_u64(node))
            .collect::<Result<Vec<_>, crate::GraphError>>()
    }

    #[cfg(any(feature = "python", test))]
    #[cfg(feature = "algorithms")]
    fn node_to_u64(&self, node: NodeIndex) -> Result<u64, crate::GraphError> {
        if self.repo.is_contiguous_u64() {
            return Ok(u64::from(node));
        }
        self.repo
            .external_node_u64(node)
            .context("internal node must map to u64 id")
            .map_err(Into::into)
    }

    #[cfg(feature = "algorithms")]
    fn walk_breadth_first(&self, start: NodeIndex, max_depth: Option<usize>) -> Vec<NodeIndex> {
        if max_depth.is_none() {
            return self.walk_breadth_first_unbounded(start);
        }

        let mut visited = vec![0u8; self.node_count()];
        let mut order = Vec::new();
        let mut frontier = vec![(start, 0usize)];
        let mut head = 0;
        visited[usize::from(start)] = 1;

        while let Some(&(node, depth)) = frontier.get(head) {
            head += 1;
            order.push(node);
            if max_depth.is_some_and(|max| depth >= max) {
                continue;
            }
            let dests = self.repo.outgoing_dests(node);
            for &dest in dests {
                if visited[usize::from(dest)] == 0 {
                    visited[usize::from(dest)] = 1;
                    frontier.push((dest, depth + 1));
                }
            }
        }

        order
    }

    #[cfg(feature = "algorithms")]
    fn walk_breadth_first_unbounded(&self, start: NodeIndex) -> Vec<NodeIndex> {
        if let Some((offsets, destinations, pending)) = self.repo.incremental_topology() {
            let mut visited = vec![0u8; self.node_count()];
            let mut frontier = Vec::with_capacity(self.node_count().min(1024));
            let mut head = 0;
            frontier.push(start);
            visited[usize::from(start)] = 1;
            while let Some(&node) = frontier.get(head) {
                head += 1;
                let i = usize::from(node);
                let dests = if pending
                    .get(i / 64)
                    .is_some_and(|bits| bits & (1 << (i % 64)) != 0)
                {
                    self.repo.outgoing_dests(node)
                } else if i + 1 < offsets.len() {
                    &destinations[offsets[i] as usize..offsets[i + 1] as usize]
                } else {
                    &[]
                };
                for &dest in dests {
                    if visited[usize::from(dest)] == 0 {
                        visited[usize::from(dest)] = 1;
                        frontier.push(dest);
                    }
                }
            }
            return frontier;
        }
        let (offsets, destinations) = self.repo.topology();
        let mut visited = vec![0u8; self.node_count()];
        let mut frontier = Vec::with_capacity(self.node_count().min(1024));
        let mut head = 0;
        frontier.push(start);
        visited[usize::from(start)] = 1;

        while let Some(&node) = frontier.get(head) {
            head += 1;
            let i = usize::from(node);
            let dests = &destinations[offsets[i] as usize..offsets[i + 1] as usize];
            for &dest in dests {
                if visited[usize::from(dest)] == 0 {
                    visited[usize::from(dest)] = 1;
                    frontier.push(dest);
                }
            }
        }

        frontier
    }

    #[cfg(feature = "algorithms")]
    fn walk_many(&self, seeds: Vec<NodeIndex>, incoming: bool) -> Vec<NodeIndex> {
        if seeds.is_empty() {
            return Vec::new();
        }
        let mut visited = vec![false; self.node_count()];
        let mut frontier = Vec::new();
        for seed in seeds {
            if !visited[usize::from(seed)] {
                visited[usize::from(seed)] = true;
                frontier.push(seed);
            }
        }
        let seed_count = frontier.len();
        let mut head = 0;
        while let Some(&node) = frontier.get(head) {
            head += 1;
            let mut visit = |neighbor: NodeIndex| {
                if !visited[usize::from(neighbor)] {
                    visited[usize::from(neighbor)] = true;
                    frontier.push(neighbor);
                }
            };
            if incoming {
                for source in self.repo.incoming(node) {
                    visit(source);
                }
            } else {
                for &dest in self.repo.outgoing_dests(node) {
                    visit(dest);
                }
            }
        }
        frontier.drain(..seed_count);
        frontier
    }

    #[cfg(feature = "algorithms")]
    fn walk_depth_first(&self, start: NodeIndex, max_depth: Option<usize>) -> Vec<NodeIndex> {
        if max_depth.is_none() {
            let (offsets, destinations) = self.repo.topology();
            let mut visited = vec![0u8; self.node_count()];
            let mut order = Vec::new();
            let mut stack = vec![start];
            while let Some(node) = stack.pop() {
                if visited[usize::from(node)] != 0 {
                    continue;
                }
                visited[usize::from(node)] = 1;
                order.push(node);
                let i = usize::from(node);
                for &dest in destinations[offsets[i] as usize..offsets[i + 1] as usize]
                    .iter()
                    .rev()
                {
                    if visited[usize::from(dest)] == 0 {
                        stack.push(dest);
                    }
                }
            }
            return order;
        }
        let mut visited = vec![0u8; self.node_count()];
        let mut order = Vec::new();
        let mut stack = vec![(start, 0usize)];

        while let Some((node, depth)) = stack.pop() {
            if visited[usize::from(node)] != 0 {
                continue;
            }
            visited[usize::from(node)] = 1;
            order.push(node);
            if max_depth.is_some_and(|max| depth >= max) {
                continue;
            }

            let dests = self.repo.outgoing_dests(node);
            for &dest in dests.iter().rev() {
                if visited[usize::from(dest)] == 0 {
                    stack.push((dest, depth + 1));
                }
            }
        }

        order
    }
}

#[cfg(all(test, feature = "algorithms"))]
mod tests {
    use super::*;
    use crate::graph::repo::{EDGE_DEST_COL, EDGE_SRC_COL, ID_COL};
    use arrow::array::record_batch;

    #[test]
    fn shortest_scratch_is_reused_and_released_with_the_graph() {
        use std::sync::{Arc, Barrier};

        let graph = Arc::new(
            Graph::<()>::from_parts([(); 6], [(0_usize, 1_usize), (1, 2), (2, 3), (3, 4)]).unwrap(),
        );
        assert!(graph.shortest_path(0_usize, 1_usize).unwrap().is_some());
        assert!(graph.repo.shortest_scratch.get().is_none());

        const WORKERS: usize = 20;
        let done = Arc::new(Barrier::new(WORKERS + 1));
        let release = Arc::new(Barrier::new(WORKERS + 1));
        let workers: Vec<_> = (0..WORKERS)
            .map(|_| {
                let graph = Arc::clone(&graph);
                let done = Arc::clone(&done);
                let release = Arc::clone(&release);
                std::thread::spawn(move || {
                    for _ in 0..10 {
                        assert_eq!(
                            graph.shortest_path(0_usize, 4_usize).unwrap().unwrap(),
                            vec![NodeId(0), NodeId(1), NodeId(2), NodeId(3), NodeId(4)]
                        );
                        assert_eq!(graph.shortest_path(0_usize, 5_usize).unwrap(), None);
                    }
                    drop(graph);
                    done.wait();
                    release.wait();
                })
            })
            .collect();
        done.wait();
        {
            let pools = graph.repo.shortest_scratch.get().unwrap();
            let mut count = 0;
            for pool in pools.iter() {
                let pool = pool.0.lock().unwrap();
                count += pool.len();
                assert!(pool.iter().all(|scratch| scratch.parents.len() == 6));
            }
            assert!(count > 0);
        }
        let repo = Arc::downgrade(&graph.repo);
        drop(graph);
        assert!(repo.upgrade().is_none());
        release.wait();
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn multi_source_reachability_uses_bfs_and_excludes_seeds() {
        let nodes = record_batch!((ID_COL, UInt64, [0, 1, 2, 3, 4, 5, 6])).unwrap();
        let edges = record_batch!(
            (ID_COL, UInt64, [0, 1, 2, 3, 4, 5, 6, 7]),
            (EDGE_SRC_COL, UInt64, [0, 0, 0, 1, 2, 3, 3, 5]),
            (EDGE_DEST_COL, UInt64, [1, 1, 2, 3, 3, 1, 3, 6])
        )
        .unwrap();
        let graph = Graph::<()>::from_arrow(nodes, edges).unwrap();
        for (seeds, ancestors, descendants) in [
            (vec![3, 6, 3], vec![1, 2, 5, 0], vec![1]),
            (vec![0, 2, 0], vec![], vec![1, 3]),
            (vec![1], vec![0, 3, 2], vec![3]),
            (vec![4], vec![], vec![]),
            (vec![], vec![], vec![]),
        ] {
            let ids: Vec<_> = seeds.iter().map(|&id| NodeId(id as usize)).collect();
            assert_eq!(
                graph.ancestors_many_u64(&seeds).unwrap(),
                Some(ancestors.clone())
            );
            assert_eq!(
                graph.descendants_many_u64(&seeds).unwrap(),
                Some(descendants.clone())
            );
            assert_eq!(
                graph.ancestors_many(&ids).unwrap(),
                ancestors
                    .into_iter()
                    .map(|id| NodeId(id as usize))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                graph.descendants_many(&ids).unwrap(),
                descendants
                    .into_iter()
                    .map(|id| NodeId(id as usize))
                    .collect::<Vec<_>>()
            );
        }
        assert_eq!(graph.ancestors_many_u64(&[3, 99]).unwrap(), None);
        assert_eq!(graph.descendants_many_u64(&[0, 99]).unwrap(), None);
        assert!(graph.ancestors_many(&[NodeId(99)]).is_err());
        assert!(graph.descendants_many(&[NodeId(99)]).is_err());
    }

    #[test]
    fn multi_source_reachability_handles_overlapping_sources() {
        let graph = Graph::<()>::from_parts([(), (), (), ()], [(0_usize, 1_usize), (1, 2), (2, 3)])
            .unwrap();
        assert_eq!(
            graph.ancestors_many(&[NodeId(2), NodeId(3)]).unwrap(),
            vec![NodeId(1), NodeId(0)]
        );
        assert_eq!(
            graph.descendants_many(&[NodeId(1), NodeId(0)]).unwrap(),
            vec![NodeId(2), NodeId(3)]
        );
    }
}
