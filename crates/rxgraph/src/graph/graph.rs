//! High-level graph API.
//!
//! [`Graph`] owns validated Arrow node/edge tables plus compact CSR adjacency.
//! Construction validates the identity schema once, maps external IDs to dense
//! internal `u32` IDs, and leaves all non-topology columns in Arrow for kernel
//! reads.
//!
//! The methods here are for topology-only queries: BFS/DFS reachability,
//! shortest path, degrees, and weakly connected components. Stateful path
//! enumeration lives in [`Graph::search`](Self::search), implemented by the
//! traversal module.

use std::{fmt, result::Result};
use std::{path::PathBuf, sync::Arc};

#[cfg(any(feature = "python", test))]
use anyhow::Context;
use anyhow::anyhow;
use arrow::record_batch::RecordBatch;

use crate::{
    graph::{EdgeIndex, EdgeRef, GraphId, NodeIndex, NodeRef, repo::Repo},
    traversal::{ParquetPaths, read_parquet_tables, read_parquet_topology},
};

pub struct Graph<T = ()> {
    pub(crate) repo: Arc<Repo>,
    pub(crate) data: T,
}

/// A node and its payload, returned by [`Graph::nodes`].
#[derive(Debug, Clone, PartialEq)]
pub struct Node<'a, P> {
    /// Node ID.
    pub id: GraphId<'a>,
    /// Node payload.
    pub payload: P,
}

/// An edge and its payload, returned by [`Graph::edges`].
#[derive(Debug, Clone, PartialEq)]
pub struct Edge<'a, P> {
    /// Edge ID.
    pub id: GraphId<'a>,
    /// Source node ID.
    pub source: GraphId<'a>,
    /// Destination node ID.
    pub destination: GraphId<'a>,
    /// Edge payload.
    pub payload: P,
}

impl<P: fmt::Debug> fmt::Display for Node<'_, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Node(id={}, payload={:?})", self.id, self.payload)
    }
}

impl<P: fmt::Debug> fmt::Display for Edge<'_, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Edge(id={}, source={}, destination={}, payload={:?})",
            self.id, self.source, self.destination, self.payload
        )
    }
}

/// A Graphviz DOT view of a graph's topology and external IDs.
pub struct Dot<'a, T>(&'a Graph<T>);

impl<T> fmt::Debug for Graph<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graph")
            .field("node_count", &self.node_count())
            .field("edge_count", &self.edge_count())
            .finish()
    }
}

fn dot_label(f: &mut fmt::Formatter<'_>, id: GraphId<'_>) -> fmt::Result {
    let label = match id {
        GraphId::U64(value) => value.to_string(),
        GraphId::Str(value) => value.into_owned(),
    };
    for ch in label.chars() {
        match ch {
            '\\' => f.write_str("\\\\")?,
            '"' => f.write_str("\\\"")?,
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            _ => write!(f, "{ch}")?,
        }
    }
    Ok(())
}

impl<T> fmt::Display for Dot<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let graph = self.0;
        writeln!(f, "digraph {{")?;
        for node in 0..graph.node_count() {
            write!(f, "    n{node} [label=\"")?;
            dot_label(
                f,
                graph
                    .repo
                    .external_node(NodeIndex(node as u32))
                    .expect("valid node ID"),
            )?;
            writeln!(f, "\"];")?;
        }
        for source in 0..graph.node_count() {
            for (edge, dest) in graph.repo.outgoing(NodeIndex(source as u32)) {
                write!(f, "    n{source} -> n{dest} [label=\"")?;
                dot_label(f, graph.repo.external_edge(edge).expect("valid edge ID"))?;
                writeln!(f, "\"];")?;
            }
        }
        f.write_str("}\n")
    }
}

impl<T> fmt::Debug for Dot<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl<T> Graph<T> {
    /// Format the graph topology as Graphviz DOT, labeling nodes and edges by ID.
    /// Payloads are not loaded. Parallel edges and self-loops are preserved.
    pub fn dot(&self) -> Dot<'_, T> {
        Dot(self)
    }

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

/// Input rows accepted by [`Graph::from_parts`].
#[doc(hidden)]
pub trait GraphRows<'id, E>: Sized {
    /// Graph produced for these row types.
    type Output;
    /// Build the graph from its node and edge rows.
    fn build(
        nodes: impl IntoIterator<Item = Self>,
        edges: impl IntoIterator<Item = E>,
    ) -> Result<Self::Output, crate::GraphError>;
}

impl<'id, I: Into<GraphId<'id>>> GraphRows<'id, (I, I, I)> for I {
    type Output = Graph;

    fn build(
        nodes: impl IntoIterator<Item = I>,
        edges: impl IntoIterator<Item = (I, I, I)>,
    ) -> Result<Self::Output, crate::GraphError> {
        Graph::from_topology_internal(nodes, edges)
    }
}

impl<'id, I: Into<GraphId<'id>>, N, E> GraphRows<'id, (I, I, I, E)> for (I, N) {
    type Output = Graph<crate::native::Native<'static, crate::native::InMemoryPayloads<N, E>>>;

    fn build(
        nodes: impl IntoIterator<Item = (I, N)>,
        edges: impl IntoIterator<Item = (I, I, I, E)>,
    ) -> Result<Self::Output, crate::GraphError> {
        Graph::from_parts_typed(nodes, edges)
    }
}

impl Graph {
    /// Build a graph from node and edge rows.
    ///
    /// Topology-only input uses node IDs and `(id, source, destination)` edges.
    /// Typed input uses `(id, payload)` nodes and `(id, source, destination, payload)` edges.
    /// Both forms require unique IDs and matching endpoint IDs. All IDs must
    /// be uniformly strings or unsigned integers.
    ///
    /// ```
    /// use rxgraph::{Graph, GraphId};
    /// let topology = Graph::from_parts(["a", "b"], [("ab", "a", "b")])?;
    /// assert_eq!(topology.shortest_path("a", "b")?, Some(vec![GraphId::from("a"), GraphId::from("b")]));
    /// let typed = Graph::from_parts([("a", 10), ("b", 20)], [("ab", "a", "b", 5)])?;
    /// assert_eq!(*typed.nodes().next().unwrap()?.payload, 10);
    /// # Ok::<(), rxgraph::GraphError>(())
    /// ```
    pub fn from_parts<'id, N, E>(
        nodes: impl IntoIterator<Item = N>,
        edges: impl IntoIterator<Item = E>,
    ) -> Result<N::Output, crate::GraphError>
    where
        N: GraphRows<'id, E>,
    {
        N::build(nodes, edges)
    }

    /// Builds a directed graph from node IDs and `(edge_id, source, destination)` tuples.
    ///
    /// Include every endpoint in `nodes`, along with any isolated nodes. IDs
    /// must be unique within each collection and use the same type throughout
    /// (`u64` or strings). Parallel edges and self-loops are supported.
    /// Node and edge order follow the input iterators.
    ///
    /// ```
    /// use rxgraph::{Graph, GraphId};
    ///
    /// let graph = Graph::from_parts(["a", "b", "c"], [("ab", "a", "b")])?;
    /// assert_eq!(graph.shortest_path("a", "b")?, Some(vec![GraphId::Str("a".into()), GraphId::Str("b".into())]));
    /// # Ok::<(), rxgraph::GraphError>(())
    /// ```
    pub(crate) fn from_topology_internal<'id, I: Into<GraphId<'id>>>(
        nodes: impl IntoIterator<Item = I>,
        edges: impl IntoIterator<Item = (I, I, I)>,
    ) -> Result<Self, crate::GraphError> {
        Ok(Self {
            repo: Arc::new(
                Repo::from_edges(nodes, edges).map_err(crate::GraphError::invalid_input)?,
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
    /// All identity columns must be uniformly `UInt64` or uniformly string.
    /// Additional columns remain available to kernel access.
    pub fn from_arrow(nodes: RecordBatch, edges: RecordBatch) -> Result<Self, crate::GraphError> {
        Ok(Self {
            repo: Arc::new(
                Repo::from_tables(nodes, edges).map_err(crate::GraphError::invalid_input)?,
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

    /// Replaces the payload (attribute) tables, reusing the existing topology.
    #[cfg(any(feature = "python", test))]
    pub(crate) fn set_payloads(
        &mut self,
        nodes: RecordBatch,
        edges: RecordBatch,
    ) -> Result<(), crate::GraphError> {
        Arc::get_mut(&mut self.repo)
            .context("cannot replace payloads while graph topology is shared")?
            .set_payloads(nodes, edges)
            .map_err(Into::into)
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

    /// Resolve a node ID or index to the graph-local index used by contexts.
    pub fn node_index<'id>(&self, id: impl Into<NodeRef<'id>>) -> Option<NodeIndex> {
        self.resolve_node(id.into().as_ref())
    }

    /// Return the external ID for a node identified by its ID or index.
    pub fn node_id_at<'id>(&self, node: impl Into<NodeRef<'id>>) -> Option<GraphId<'_>> {
        self.resolve_node(node.into())
            .and_then(|index| self.repo.external_node(index))
    }

    /// Topology-only breadth-first traversal from a node ID or index.
    pub fn bfs<'id>(
        &self,
        start: impl Into<NodeRef<'id>>,
        max_depth: Option<usize>,
    ) -> Result<Vec<GraphId<'_>>, crate::GraphError> {
        let start = start.into();
        let start = self.required_internal_node(start.as_ref())?;
        Ok(self
            .walk_breadth_first(start, max_depth)
            .into_iter()
            .map(|node| self.external_node(node))
            .collect())
    }

    /// Breadth-first traversal, calling `visit` for each newly discovered node.
    /// The callback receives the edge's external IDs and destination depth.
    /// Nodes are visited once globally; the starting node has no incoming callback.
    pub(crate) fn bfs_observe<'graph, 'id>(
        &'graph self,
        start: impl Into<NodeRef<'id>>,
        max_depth: Option<usize>,
        mut visit: impl FnMut(crate::traversal::Candidate),
    ) -> Result<Vec<GraphId<'graph>>, crate::GraphError> {
        let start = start.into();
        let start = self.required_internal_node(start.as_ref())?;
        let mut seen = vec![false; self.node_count()];
        let mut queue = vec![(start, 0usize)];
        let mut index = 0;
        seen[usize::from(start)] = true;
        while let Some(&(node, depth)) = queue.get(index) {
            index += 1;
            if max_depth.is_some_and(|limit| depth >= limit) {
                continue;
            }
            for (edge, dest) in self.repo.outgoing(node) {
                if !seen[usize::from(dest)] {
                    seen[usize::from(dest)] = true;
                    visit(crate::traversal::Candidate {
                        src: node,
                        edge,
                        dest,
                        depth: depth + 1,
                    });
                    queue.push((dest, depth + 1));
                }
            }
        }
        Ok(queue
            .into_iter()
            .map(|(node, _)| self.external_node(node))
            .collect())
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

    /// Topology-only depth-first traversal from a node ID or index.
    pub fn dfs<'id>(
        &self,
        start: impl Into<NodeRef<'id>>,
        max_depth: Option<usize>,
    ) -> Result<Vec<GraphId<'_>>, crate::GraphError> {
        let start = start.into();
        let start = self.required_internal_node(start.as_ref())?;
        Ok(self
            .walk_depth_first(start, max_depth)
            .into_iter()
            .map(|node| self.external_node(node))
            .collect())
    }

    /// Depth-first traversal, calling `visit` for each newly discovered node.
    /// The callback receives the edge's external IDs and destination depth.
    /// Nodes are visited once globally; the starting node has no incoming callback.
    pub(crate) fn dfs_observe<'graph, 'id>(
        &'graph self,
        start: impl Into<NodeRef<'id>>,
        max_depth: Option<usize>,
        mut visit: impl FnMut(crate::traversal::Candidate),
    ) -> Result<Vec<GraphId<'graph>>, crate::GraphError> {
        let start = start.into();
        let start = self.required_internal_node(start.as_ref())?;
        let mut seen = vec![false; self.node_count()];
        let mut stack = vec![(start, 0usize, None)];
        let mut order = Vec::new();
        while let Some((node, depth, incoming)) = stack.pop() {
            if seen[usize::from(node)] {
                continue;
            }
            seen[usize::from(node)] = true;
            if let Some((src, edge)) = incoming {
                visit(crate::traversal::Candidate {
                    src,
                    edge,
                    dest: node,
                    depth,
                });
            }
            order.push(self.external_node(node));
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
    pub fn ancestors_many<'id, I: Clone + Into<NodeRef<'id>>>(
        &self,
        targets: &[I],
    ) -> Result<Vec<GraphId<'_>>, crate::GraphError> {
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
    pub fn descendants_many<'id, I: Clone + Into<NodeRef<'id>>>(
        &self,
        sources: &[I],
    ) -> Result<Vec<GraphId<'_>>, crate::GraphError> {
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

    /// Shortest unweighted directed path between two node IDs or indexes.
    pub fn shortest_path<'id>(
        &self,
        source: impl Into<NodeRef<'id>>,
        target: impl Into<NodeRef<'id>>,
    ) -> Result<Option<Vec<GraphId<'_>>>, crate::GraphError> {
        let source = source.into();
        let target = target.into();
        let source = self.required_internal_node(source.as_ref())?;
        let target = self.required_internal_node(target.as_ref())?;

        if source == target {
            return Ok(Some(vec![self.external_node(source)]));
        }

        let mut visited = vec![0u8; self.node_count()];
        let mut parent = vec![None; self.node_count()];
        let mut frontier = vec![source];
        let mut head = 0;
        visited[usize::from(source)] = 1;

        while let Some(&node) = frontier.get(head) {
            head += 1;
            let (_, dests) = self.repo.outgoing_slice(node);
            for &dest in dests {
                let dest_idx = usize::from(dest);
                if visited[dest_idx] != 0 {
                    continue;
                }

                visited[dest_idx] = 1;
                parent[dest_idx] = Some(node);
                if dest == target {
                    return Ok(Some(self.materialize_path(source, target, &parent)));
                }
                frontier.push(dest);
            }
        }

        Ok(None)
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
        let Some(source) = self.repo.internal_node_u64(source) else {
            return Ok(None);
        };
        let Some(target) = self.repo.internal_node_u64(target) else {
            return Ok(None);
        };

        if source == target {
            return Ok(Some(Some(vec![source_external])));
        }

        let mut visited = vec![0u8; self.node_count()];
        let mut parent = vec![NodeIndex::MAX; self.node_count()];
        let mut frontier = vec![source];
        let mut head = 0;
        visited[usize::from(source)] = 1;

        while let Some(&node) = frontier.get(head) {
            head += 1;
            let (_, dests) = self.repo.outgoing_slice(node);
            for &dest in dests {
                let dest_idx = usize::from(dest);
                if visited[dest_idx] != 0 {
                    continue;
                }

                visited[dest_idx] = 1;
                parent[dest_idx] = node;
                if dest == target {
                    return self.materialize_path_u64(source, target, &parent).map(Some);
                }
                frontier.push(dest);
            }
        }

        Ok(Some(None))
    }

    /// Out-degree for each node, paired with its graph ID in node order.
    pub fn out_degrees(&self) -> impl ExactSizeIterator<Item = (GraphId<'_>, usize)> + '_ {
        self.degrees_with_ids(self.repo.out_degrees())
    }

    /// In-degree for each node, paired with its graph ID in node order.
    pub fn in_degrees(&self) -> impl ExactSizeIterator<Item = (GraphId<'_>, usize)> + '_ {
        self.degrees_with_ids(self.repo.in_degrees())
    }

    /// In-degree plus out-degree for each node, paired with its graph ID in node order.
    pub fn degrees(&self) -> impl ExactSizeIterator<Item = (GraphId<'_>, usize)> + '_ {
        self.degrees_with_ids(self.repo.degrees())
    }

    fn degrees_with_ids(
        &self,
        degrees: Vec<usize>,
    ) -> impl ExactSizeIterator<Item = (GraphId<'_>, usize)> + '_ {
        degrees
            .into_iter()
            .enumerate()
            .map(|(index, degree)| (self.external_node(NodeIndex(index as u32)), degree))
    }

    /// Weakly connected components, materialized as external node IDs.
    pub fn weakly_connected_components(&self) -> Vec<Vec<GraphId<'_>>> {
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

                let (_, dests) = self.repo.outgoing_slice(node);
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

    pub(crate) fn resolve_node(&self, node: NodeRef<'_>) -> Option<NodeIndex> {
        match node {
            NodeRef::Id(id) => self.repo.internal_node(id),
            NodeRef::Index(index) => (usize::from(index) < self.node_count()).then_some(index),
        }
    }

    pub(crate) fn resolve_edge(&self, edge: EdgeRef<'_>) -> Option<EdgeIndex> {
        match edge {
            EdgeRef::Id(id) => self.repo.internal_edge(id),
            EdgeRef::Index(index) => (usize::from(index) < self.edge_count()).then_some(index),
        }
    }

    fn required_internal_node(&self, node: NodeRef<'_>) -> Result<NodeIndex, crate::GraphError> {
        self.resolve_node(node.as_ref())
            .ok_or_else(|| anyhow!("node id {node} is not present in the graph").into())
    }

    fn external_node(&self, node: NodeIndex) -> GraphId<'_> {
        self.repo
            .external_node(node)
            .expect("internal node must map to external id")
    }

    #[cfg(any(feature = "python", test))]
    fn materialize_nodes_u64(
        &self,
        nodes: Vec<NodeIndex>,
    ) -> Result<Option<Vec<u64>>, crate::GraphError> {
        self.materialize_nodes_u64_slice(&nodes).map(Some)
    }

    #[cfg(any(feature = "python", test))]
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
    fn node_to_u64(&self, node: NodeIndex) -> Result<u64, crate::GraphError> {
        if self.repo.is_contiguous_u64() {
            return Ok(u64::from(node));
        }
        self.repo
            .external_node_u64(node)
            .context("internal node must map to u64 id")
            .map_err(Into::into)
    }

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
            let (_, dests) = self.repo.outgoing_slice(node);
            for &dest in dests {
                if visited[usize::from(dest)] == 0 {
                    visited[usize::from(dest)] = 1;
                    frontier.push((dest, depth + 1));
                }
            }
        }

        order
    }

    fn walk_breadth_first_unbounded(&self, start: NodeIndex) -> Vec<NodeIndex> {
        let mut visited = vec![0u8; self.node_count()];
        let mut frontier = Vec::with_capacity(self.node_count().min(1024));
        let mut head = 0;
        frontier.push(start);
        visited[usize::from(start)] = 1;

        while let Some(&node) = frontier.get(head) {
            head += 1;
            let (_, dests) = self.repo.outgoing_slice(node);
            for &dest in dests {
                if visited[usize::from(dest)] == 0 {
                    visited[usize::from(dest)] = 1;
                    frontier.push(dest);
                }
            }
        }

        frontier
    }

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
                for &dest in self.repo.outgoing_slice(node).1 {
                    visit(dest);
                }
            }
        }
        frontier.drain(..seed_count);
        frontier
    }

    fn walk_depth_first(&self, start: NodeIndex, max_depth: Option<usize>) -> Vec<NodeIndex> {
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

            let (_, dests) = self.repo.outgoing_slice(node);
            for &dest in dests.iter().rev() {
                if visited[usize::from(dest)] == 0 {
                    stack.push((dest, depth + 1));
                }
            }
        }

        order
    }

    fn materialize_path(
        &self,
        source: NodeIndex,
        target: NodeIndex,
        parent: &[Option<NodeIndex>],
    ) -> Vec<GraphId<'_>> {
        let mut path = Vec::new();
        let mut node = target;

        while node != source {
            path.push(self.external_node(node));
            node = parent[usize::from(node)].expect("target has a parent chain");
        }
        path.push(self.external_node(source));
        path.reverse();
        path
    }

    #[cfg(feature = "python")]
    fn materialize_path_u64(
        &self,
        source: NodeIndex,
        target: NodeIndex,
        parent: &[NodeIndex],
    ) -> Result<Option<Vec<u64>>, crate::GraphError> {
        let mut path = Vec::new();
        let mut node = target;

        while node != source {
            path.push(if self.repo.is_contiguous_u64() {
                u64::from(node)
            } else {
                self.repo
                    .external_node_u64(node)
                    .context("internal node must map to u64 id")?
            });
            node = parent[usize::from(node)];
            debug_assert_ne!(node, NodeIndex::MAX);
        }
        path.push(if self.repo.is_contiguous_u64() {
            u64::from(source)
        } else {
            self.repo
                .external_node_u64(source)
                .context("internal node must map to u64 id")?
        });
        path.reverse();
        Ok(Some(path))
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::record_batch;

    use super::*;
    use crate::graph::repo::{EDGE_DEST_COL, EDGE_SRC_COL, ID_COL};

    #[test]
    fn multi_source_reachability_uses_bfs_and_excludes_seeds() {
        let nodes = record_batch!((ID_COL, UInt64, [10, 20, 30, 40, 50, 60, 70])).unwrap();
        let edges = record_batch!(
            (ID_COL, UInt64, [1, 2, 3, 4, 5, 6, 7, 8]),
            (EDGE_SRC_COL, UInt64, [10, 10, 10, 20, 30, 40, 40, 60]),
            (EDGE_DEST_COL, UInt64, [20, 20, 30, 40, 40, 20, 40, 70])
        )
        .unwrap();
        let graph = Graph::from_arrow(nodes, edges).unwrap();

        for (seeds, ancestors, descendants) in [
            (vec![40, 70, 40], vec![20, 30, 60, 10], vec![20]),
            (vec![10, 30, 10], vec![], vec![20, 40]),
            (vec![20], vec![10, 40, 30], vec![40]),
            (vec![50], vec![], vec![]),
            (vec![], vec![], vec![]),
        ] {
            let ids: Vec<_> = seeds.iter().copied().map(GraphId::U64).collect();
            assert_eq!(
                graph.ancestors_many(&seeds).unwrap(),
                graph.ancestors_many(&ids).unwrap()
            );
            assert_eq!(
                graph.descendants_many(&seeds).unwrap(),
                graph.descendants_many(&ids).unwrap()
            );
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
                ancestors.into_iter().map(GraphId::U64).collect::<Vec<_>>()
            );
            assert_eq!(
                graph.descendants_many(&ids).unwrap(),
                descendants
                    .into_iter()
                    .map(GraphId::U64)
                    .collect::<Vec<_>>()
            );
        }
        assert_eq!(graph.ancestors_many_u64(&[40, 99]).unwrap(), None);
        assert_eq!(graph.descendants_many_u64(&[10, 99]).unwrap(), None);
        assert!(graph.ancestors_many(&[GraphId::U64(99)]).is_err());
        assert!(graph.descendants_many(&[GraphId::U64(99)]).is_err());
    }

    #[test]
    fn multi_source_reachability_supports_string_ids() {
        let nodes = record_batch!((ID_COL, Utf8, ["a", "b", "c", "d"])).unwrap();
        let edges = record_batch!(
            (ID_COL, Utf8, ["ab", "bc", "cd"]),
            (EDGE_SRC_COL, Utf8, ["a", "b", "c"]),
            (EDGE_DEST_COL, Utf8, ["b", "c", "d"])
        )
        .unwrap();
        let graph = Graph::from_arrow(nodes, edges).unwrap();
        assert_eq!(
            graph.ancestors_many(&["c", "d"]).unwrap(),
            vec![GraphId::Str("b".into()), GraphId::Str("a".into())]
        );
        assert_eq!(
            graph.descendants_many(&["b", "a"]).unwrap(),
            vec![GraphId::Str("c".into()), GraphId::Str("d".into())]
        );
        assert_eq!(
            graph
                .ancestors_many(&[GraphId::Str("c".into()), GraphId::Str("d".into())])
                .unwrap(),
            vec![GraphId::Str("b".into()), GraphId::Str("a".into())]
        );
        assert_eq!(
            graph
                .descendants_many(&[GraphId::Str("b".into()), GraphId::Str("a".into())])
                .unwrap(),
            vec![GraphId::Str("c".into()), GraphId::Str("d".into())]
        );
        assert_eq!(graph.ancestors_many_u64(&[]).unwrap(), None);
        assert_eq!(graph.descendants_many_u64(&[]).unwrap(), None);
        assert!(
            graph
                .ancestors_many(&[GraphId::Str("missing".into())])
                .is_err()
        );
        assert!(
            graph
                .descendants_many(&[GraphId::Str("missing".into())])
                .is_err()
        );
    }
}
