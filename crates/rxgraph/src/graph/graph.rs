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

use std::{fmt, result::Result};
use std::{path::PathBuf, sync::Arc};

#[cfg(any(feature = "python", test))]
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

/// A Graphviz DOT representation of a graph.
pub struct Dot(String);

impl fmt::Display for Dot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl fmt::Debug for Dot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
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

fn dot_label(id: usize, payload: Option<String>) -> String {
    let label = match payload {
        Some(payload) => format!("{id}: {payload}"),
        None => id.to_string(),
    };
    let mut escaped = String::with_capacity(label.len());
    for ch in label.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            ch => escaped.push(ch),
        }
    }
    escaped
}

pub(crate) fn render_dot<N, E>(
    nodes: impl Iterator<Item = Result<Node<N>, crate::GraphError>>,
    edges: impl Iterator<Item = Result<Edge<E>, crate::GraphError>>,
    node_payload: impl Fn(&N) -> Option<String>,
    edge_payload: impl Fn(&E) -> Option<String>,
) -> Result<Dot, crate::GraphError> {
    use std::fmt::Write;

    let mut output = String::from("digraph {\n");
    for node in nodes {
        let node = node?;
        let label = dot_label(node.id.0, node_payload(&node.payload));
        writeln!(output, "    n{} [label=\"{label}\"];", node.id.0).unwrap();
    }
    for edge in edges {
        let edge = edge?;
        let label = dot_label(edge.id.0, edge_payload(&edge.payload));
        writeln!(
            output,
            "    n{} -> n{} [label=\"{label}\"];",
            edge.source.0, edge.destination.0
        )
        .unwrap();
    }
    output.push_str("}\n");
    Ok(Dot(output))
}

impl Graph {
    /// Render DOT labels with IDs and Arrow payloads.
    ///
    /// Returns an error if a payload cannot be read.
    pub fn dot(&self) -> Result<Dot, crate::GraphError> {
        render_dot(
            self.nodes(),
            self.edges(),
            |row| (!row.schema().fields().is_empty()).then(|| format!("{row:?}")),
            |row| (!row.schema().fields().is_empty()).then(|| format!("{row:?}")),
        )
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
}

impl<I: Into<NodeId>> GraphRows<(I, I)> for () {
    type Output = Graph;
    type Node = ();
    type Edge = ();

    fn build(
        nodes: impl IntoIterator<Item = ()>,
        edges: impl IntoIterator<Item = (I, I)>,
    ) -> Result<Self::Output, crate::GraphError> {
        Graph::from_topology_internal(
            nodes.into_iter().enumerate().map(|(id, ())| NodeId(id)),
            edges
                .into_iter()
                .enumerate()
                .map(|(id, (src, dest))| (NodeId(id), src.into(), dest.into())),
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
        Graph::from_parts_typed(nodes, edges)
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
    /// assert_eq!(topology.shortest_path(NodeId(0), NodeId(1))?, Some(vec![NodeId(0), NodeId(1)]));
    /// let typed = Graph::from_parts([10, 20], [(NodeId(0), NodeId(1), 5)])?;
    /// assert_eq!(*typed.nodes().next().unwrap()?.payload, 10);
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

    pub(crate) fn from_topology_internal<I: Into<NodeId>>(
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

    /// Topology-only breadth-first traversal from a node ID.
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
    pub(crate) fn bfs_observe(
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

    /// Topology-only depth-first traversal from a node ID.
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
    pub(crate) fn dfs_observe(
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
            order.push(self.external_node(node));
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

        let (_, neighbors) = self.repo.outgoing_slice(source);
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

        // An unset parent also marks an unvisited node.
        let mut parent = vec![NodeIndex::MAX; self.node_count()];
        let mut frontier = vec![source];
        let mut head = 0;
        parent[usize::from(source)] = source;

        while let Some(&node) = frontier.get(head) {
            head += 1;
            let (_, dests) = self.repo.outgoing_slice(node);
            for &dest in dests {
                let dest_idx = usize::from(dest);
                if parent[dest_idx] != NodeIndex::MAX {
                    continue;
                }

                parent[dest_idx] = node;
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

        let (_, neighbors) = self.repo.outgoing_slice(source);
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

        // An unset parent also marks an unvisited node.
        let mut parent = vec![NodeIndex::MAX; self.node_count()];
        let mut frontier = vec![source];
        let mut head = 0;
        parent[usize::from(source)] = source;

        while let Some(&node) = frontier.get(head) {
            head += 1;
            let (_, dests) = self.repo.outgoing_slice(node);
            for &dest in dests {
                let dest_idx = usize::from(dest);
                if parent[dest_idx] != NodeIndex::MAX {
                    continue;
                }

                parent[dest_idx] = node;
                if dest == target {
                    return self.materialize_path_u64(source, target, &parent).map(Some);
                }
                frontier.push(dest);
            }
        }

        Ok(Some(None))
    }

    // Probe bounded work before allocating graph-sized BFS arrays. A direct
    // edge always takes precedence over a two-hop path, even with self loops
    // or duplicate neighbors. `source` denotes a direct edge.
    fn short_path_via(
        &self,
        source: NodeIndex,
        target: NodeIndex,
        neighbors: &[NodeIndex],
    ) -> Option<NodeIndex> {
        const DIRECT_PROBE: usize = 16;
        const SECOND_HOP_PROBE: usize = 64;

        if neighbors
            .iter()
            .take(DIRECT_PROBE)
            .any(|&node| node == target)
        {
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
            for &next in self.repo.outgoing_slice(via).1 {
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

    pub(crate) fn resolve_node(&self, node: NodeId) -> Option<NodeIndex> {
        self.repo.internal_node(node)
    }

    pub(crate) fn resolve_edge(&self, edge: EdgeId) -> Option<EdgeIndex> {
        self.repo.internal_edge(edge)
    }

    fn required_internal_node(&self, node: NodeId) -> Result<NodeIndex, crate::GraphError> {
        self.resolve_node(node)
            .ok_or_else(|| anyhow!("node id {node} is not present in the graph").into())
    }

    fn external_node(&self, node: NodeIndex) -> NodeId {
        self.repo
            .external_node(node)
            .expect("node index must be in range")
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
        if max_depth.is_none() {
            let mut visited = vec![0u8; self.node_count()];
            let mut order = Vec::new();
            let mut stack = vec![start];
            while let Some(node) = stack.pop() {
                if visited[usize::from(node)] != 0 {
                    continue;
                }
                visited[usize::from(node)] = 1;
                order.push(node);
                for &dest in self.repo.outgoing_slice(node).1.iter().rev() {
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
        parent: &[NodeIndex],
    ) -> Vec<NodeId> {
        let mut path = Vec::new();
        let mut node = target;

        while node != source {
            path.push(self.external_node(node));
            node = parent[usize::from(node)];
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
    use super::*;
    use crate::graph::repo::{EDGE_DEST_COL, EDGE_SRC_COL, ID_COL};
    use arrow::array::record_batch;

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
