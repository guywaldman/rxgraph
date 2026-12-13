//! Native payloads attached to a graph's compact topology.

use std::collections::{
    HashMap,
    hash_map::{Entry, RandomState},
};
use std::hash::{BuildHasher, Hash};
use std::marker::PhantomData;
use std::result::Result;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result as AnyResult};

use super::{EdgeCtx, FirstResult, GraphStore, Kernel, OutgoingEdge, SearchResult, StartCtx};
use crate::{
    Edge, EdgeId, GraphStorage as Graph, Neighbor, Node, NodeId, NodeIndex, SearchOptions,
    traversal::{ownership::Owner, stream::TypedSearchStream},
};

type OutgoingRows = OnceLock<Vec<OnceLock<Vec<OutgoingEdge>>>>;

pub(super) struct ClosureKernel<F, S, N, E, X> {
    initial: S,
    transition: F,
    marker: PhantomData<fn(N, E) -> X>,
}

impl<F, S, N, E, X> ClosureKernel<F, S, N, E, X> {
    pub(super) fn new(initial: S, transition: F) -> Self {
        Self {
            initial,
            transition,
            marker: PhantomData,
        }
    }
}

impl<F, S, N, E, X> Kernel for ClosureKernel<F, S, N, E, X>
where
    S: Clone,
    X: std::error::Error + Send + Sync + 'static,
    F: Fn(&EdgeCtx<'_, '_, N, E, S>) -> Result<crate::Transition<S>, X>,
{
    type Node = N;
    type Edge = E;
    type State = S;
    type Error = X;

    fn initial_state(&self, _: &StartCtx<'_, N, E>) -> Result<S, X> {
        Ok(self.initial.clone())
    }

    fn transition(&self, cx: &EdgeCtx<'_, '_, N, E, S>) -> Result<crate::Transition<S>, X> {
        (self.transition)(cx)
    }
}

#[doc(hidden)]
pub struct Native<'a, P> {
    graph: Option<Owner<'a, Graph>>,
    payloads: P,
    pub(super) outgoing: OutgoingRows,
    parallel: bool,
}

impl<P> Graph<Native<'_, P>> {
    pub(crate) fn payloads(&self) -> &P {
        &self.data.payloads
    }

    pub(crate) fn with_native(graph: Owner<'_, Graph>, payloads: P) -> Graph<Native<'_, P>> {
        Graph {
            repo: Arc::clone(&graph.repo),
            data: Native {
                graph: Some(graph),
                payloads,
                outgoing: OnceLock::new(),
                parallel: true,
            },
        }
    }

    fn options(&self, mut options: SearchOptions) -> SearchOptions {
        options.parallel &= self.data.parallel;
        options
    }
}

impl<P: GraphStore> Graph<Native<'_, P>> {
    /// Render DOT labels with IDs and `Debug` payloads, loading rows as needed.
    #[cfg(feature = "display")]
    pub fn dot(&self) -> Result<crate::Dot, crate::GraphError>
    where
        P::Node: std::fmt::Debug,
        P::Edge: std::fmt::Debug,
    {
        self.dot_with(
            |node| crate::graph::default_label(node.id.0, Some(format!("{:?}", node.payload))),
            |edge| crate::graph::default_label(edge.id.0, Some(format!("{:?}", edge.payload))),
        )
    }

    /// Render DOT using caller-provided node and edge labels.
    #[cfg(feature = "display")]
    pub fn dot_with(
        &self,
        node_label: impl FnMut(&Node<&P::Node>) -> String,
        edge_label: impl FnMut(&Edge<&P::Edge>) -> String,
    ) -> Result<crate::Dot, crate::GraphError> {
        crate::graph::render_dot(self.try_nodes(), self.try_edges(), node_label, edge_label)
    }

    /// Render a Mermaid flowchart with IDs and `Debug` payloads.
    #[cfg(feature = "display")]
    pub fn mermaid(&self) -> Result<crate::Mermaid, crate::GraphError>
    where
        P::Node: std::fmt::Debug,
        P::Edge: std::fmt::Debug,
    {
        self.mermaid_with(
            |node| crate::graph::default_label(node.id.0, Some(format!("{:?}", node.payload))),
            |edge| crate::graph::default_label(edge.id.0, Some(format!("{:?}", edge.payload))),
        )
    }

    /// Render a Mermaid flowchart using caller-provided node and edge labels.
    #[cfg(feature = "display")]
    pub fn mermaid_with(
        &self,
        node_label: impl FnMut(&Node<&P::Node>) -> String,
        edge_label: impl FnMut(&Edge<&P::Edge>) -> String,
    ) -> Result<crate::Mermaid, crate::GraphError> {
        crate::graph::render_mermaid(self.try_nodes(), self.try_edges(), node_label, edge_label)
    }

    /// Iterate over outgoing edges and destination payloads from a custom store.
    /// Store errors are returned by the iterator as payloads are loaded.
    #[allow(clippy::type_complexity)]
    pub fn try_outgoing(
        &self,
        source: impl Into<NodeId>,
    ) -> Result<
        impl Iterator<Item = Result<Neighbor<&P::Node, &P::Edge>, crate::GraphError>> + '_,
        crate::GraphError,
    > {
        let source = source.into();
        let index = self.required_internal_node(source)?;
        Ok(self.repo.outgoing(index).map(move |(edge, dest)| {
            Ok(Neighbor {
                node: Node {
                    id: dest.into(),
                    payload: self.data.payloads.node(dest.into())?,
                },
                edge: Edge {
                    id: edge.into(),
                    source,
                    destination: dest.into(),
                    payload: self.data.payloads.edge(edge.into())?,
                },
            })
        }))
    }

    /// Iterate over incoming edges and source payloads from a custom store.
    /// The reverse adjacency index is built on first use.
    #[allow(clippy::type_complexity)]
    pub fn try_incoming(
        &self,
        destination: impl Into<NodeId>,
    ) -> Result<
        impl Iterator<Item = Result<Neighbor<&P::Node, &P::Edge>, crate::GraphError>> + '_,
        crate::GraphError,
    > {
        let destination = destination.into();
        let index = self.required_internal_node(destination)?;
        Ok(self.repo.incoming_edges(index).map(move |(edge, source)| {
            Ok(Neighbor {
                node: Node {
                    id: source.into(),
                    payload: self.data.payloads.node(source.into())?,
                },
                edge: Edge {
                    id: edge.into(),
                    source: source.into(),
                    destination,
                    payload: self.data.payloads.edge(edge.into())?,
                },
            })
        }))
    }

    /// Read a node payload by graph-local ID.
    pub fn node_at(&self, node: impl Into<crate::NodeId>) -> Result<&P::Node, crate::GraphError> {
        let node = node.into();
        let index = self
            .resolve_node(node)
            .ok_or_else(|| crate::GraphError::message(format!("unknown node {node}")))?;
        self.data.payloads.node(index.into())
    }

    /// Find the first matching node in breadth-first order, including `start`.
    #[cfg(feature = "algorithms")]
    pub fn bfs_find(
        &self,
        start: impl Into<NodeId>,
        max_depth: Option<usize>,
        mut matches: impl FnMut(&P::Node) -> bool,
    ) -> Result<Option<NodeId>, crate::GraphError> {
        self.find_observe(start.into(), max_depth, false, |id| {
            Ok(matches(self.node_at(id)?))
        })
    }

    /// Find the first matching node in depth-first order, including `start`.
    #[cfg(feature = "algorithms")]
    pub fn dfs_find(
        &self,
        start: impl Into<NodeId>,
        max_depth: Option<usize>,
        mut matches: impl FnMut(&P::Node) -> bool,
    ) -> Result<Option<NodeId>, crate::GraphError> {
        self.find_observe(start.into(), max_depth, true, |id| {
            Ok(matches(self.node_at(id)?))
        })
    }

    /// Read an edge payload by graph-local ID.
    pub fn edge_at(&self, edge: impl Into<crate::EdgeId>) -> Result<&P::Edge, crate::GraphError> {
        let edge = edge.into();
        let index = self
            .resolve_edge(edge)
            .ok_or_else(|| crate::GraphError::message(format!("unknown edge {edge}")))?;
        self.data.payloads.edge(index.into())
    }

    /// Iterate over node IDs and payloads in input order. Payloads are loaded on demand.
    pub fn try_nodes(
        &self,
    ) -> impl Iterator<Item = Result<Node<&P::Node>, crate::GraphError>> + '_ {
        (0..self.node_count()).map(|id| {
            Ok(Node {
                id: self
                    .repo
                    .external_node(NodeIndex(id as u32))
                    .expect("valid node ID"),
                payload: self.data.payloads.node(NodeId(id))?,
            })
        })
    }

    /// Iterate over edge IDs, endpoints and payloads, grouped by source node.
    /// Payloads are loaded on demand.
    pub fn try_edges(
        &self,
    ) -> impl Iterator<Item = Result<Edge<&P::Edge>, crate::GraphError>> + '_ {
        (0..self.node_count()).flat_map(move |src| {
            self.repo
                .outgoing(NodeIndex(src as u32))
                .map(move |(edge, dest)| {
                    Ok(Edge {
                        id: self.repo.external_edge(edge).expect("valid edge ID"),
                        source: self
                            .repo
                            .external_node(NodeIndex(src as u32))
                            .expect("valid source ID"),
                        destination: self.repo.external_node(dest).expect("valid destination ID"),
                        payload: self.data.payloads.edge(edge.into())?,
                    })
                })
        })
    }
}

impl Graph {
    /// Creates an empty graph for typed node and edge payloads.
    ///
    /// Node and edge IDs are their positions in the graph.
    pub fn new<N, E>() -> Graph<Native<'static, InMemoryPayloads<N, E>>> {
        Self::from_parts_typed([] as [N; 0], [] as [(NodeId, NodeId, E); 0])
            .expect("empty topology is valid")
    }

    /// Builds topology and typed payload storage from node and edge rows.
    pub(crate) fn from_parts_typed<I: Into<NodeId>, N, E>(
        nodes: impl IntoIterator<Item = N>,
        edges: impl IntoIterator<Item = (I, I, E)>,
    ) -> Result<Graph<Native<'static, InMemoryPayloads<N, E>>>, crate::GraphError> {
        Self::from_parts_typed_with_options(nodes, edges, crate::BuildOptions::default())
    }

    pub(crate) fn from_parts_typed_with_options<I: Into<NodeId>, N, E>(
        nodes: impl IntoIterator<Item = N>,
        edges: impl IntoIterator<Item = (I, I, E)>,
        options: crate::BuildOptions,
    ) -> Result<Graph<Native<'static, InMemoryPayloads<N, E>>>, crate::GraphError> {
        let nodes = nodes.into_iter();
        let edges = edges.into_iter();
        let mut payloads = InMemoryPayloads {
            nodes: Vec::with_capacity(nodes.size_hint().0),
            edges: Vec::with_capacity(edges.size_hint().0),
            node_index: None,
            edge_index: None,
        };
        let graph = Graph::from_topology_with_options(
            nodes.enumerate().map(|(id, payload)| {
                payloads.nodes.push(payload);
                NodeId(id)
            }),
            edges.enumerate().map(|(id, (src, dest, payload))| {
                payloads.edges.push(payload);
                (NodeId(id), src.into(), dest.into())
            }),
            options,
        )?;
        Ok(Graph::with_native(Owner::Shared(Arc::new(graph)), payloads))
    }

    /// Attaches a provider indexed by this graph's internal node and edge IDs.
    pub fn with_store<P: GraphStore>(
        &self,
        payloads: P,
    ) -> Result<Graph<Native<'_, P>>, crate::GraphError> {
        payloads.validate(self)?;
        Ok(Graph::with_native(Owner::Borrowed(self), payloads))
    }
}

impl Graph<Native<'static, InMemoryPayloads<(), ()>>> {
    /// Build a columnar graph from Arrow tables.
    pub fn from_arrow(
        nodes: arrow::record_batch::RecordBatch,
        edges: arrow::record_batch::RecordBatch,
    ) -> Result<Graph, crate::GraphError> {
        Graph::<()>::from_arrow(nodes, edges)
    }

    /// Build an Arrow-backed graph with explicit construction options.
    pub fn from_arrow_with_options(
        nodes: arrow::record_batch::RecordBatch,
        edges: arrow::record_batch::RecordBatch,
        options: crate::BuildOptions,
    ) -> Result<Graph, crate::GraphError> {
        Graph::<()>::from_arrow_with_options(nodes, edges, options)
    }

    /// Load a columnar graph from Parquet files.
    pub fn from_parquet(
        nodes: std::path::PathBuf,
        edges: std::path::PathBuf,
    ) -> Result<Graph, crate::GraphError> {
        Graph::<()>::from_parquet(nodes, edges)
    }

    /// Load graph topology from Parquet files.
    pub fn from_parquet_topology(
        nodes: std::path::PathBuf,
        edges: std::path::PathBuf,
    ) -> Result<Graph, crate::GraphError> {
        Graph::<()>::from_parquet_topology(nodes, edges)
    }
}

impl<N, E> Default for Graph<Native<'static, InMemoryPayloads<N, E>>> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N, E> Graph<Native<'static, InMemoryPayloads<N, E>>> {
    /// Iterate over outgoing edges and their destination payloads.
    /// An unknown node ID returns an error.
    pub fn outgoing(
        &self,
        source: impl Into<NodeId>,
    ) -> Result<impl Iterator<Item = Neighbor<&N, &E>> + '_, crate::GraphError> {
        let source = source.into();
        let index = self.required_internal_node(source)?;
        Ok(self.repo.outgoing(index).map(move |(edge, dest)| Neighbor {
            node: Node {
                id: dest.into(),
                payload: &self.data.payloads.nodes[usize::from(dest)],
            },
            edge: Edge {
                id: edge.into(),
                source,
                destination: dest.into(),
                payload: &self.data.payloads.edges[usize::from(edge)],
            },
        }))
    }

    /// Iterate over incoming edges and their source payloads.
    /// The reverse adjacency index is built on first use.
    pub fn incoming(
        &self,
        destination: impl Into<NodeId>,
    ) -> Result<impl Iterator<Item = Neighbor<&N, &E>> + '_, crate::GraphError> {
        let destination = destination.into();
        let index = self.required_internal_node(destination)?;
        Ok(self
            .repo
            .incoming_edges(index)
            .map(move |(edge, source)| Neighbor {
                node: Node {
                    id: source.into(),
                    payload: &self.data.payloads.nodes[usize::from(source)],
                },
                edge: Edge {
                    id: edge.into(),
                    source: source.into(),
                    destination,
                    payload: &self.data.payloads.edges[usize::from(edge)],
                },
            }))
    }

    /// Iterate over node IDs and payloads in input order.
    pub fn nodes(&self) -> impl ExactSizeIterator<Item = Node<&N>> + '_ {
        self.data
            .payloads
            .nodes
            .iter()
            .enumerate()
            .map(|(id, payload)| Node {
                id: NodeId(id),
                payload,
            })
    }

    /// Iterate over edge IDs, endpoints and payloads, grouped by source node.
    pub fn edges(&self) -> impl Iterator<Item = Edge<&E>> + '_ {
        (0..self.node_count()).flat_map(move |src| {
            self.repo
                .outgoing(NodeIndex(src as u32))
                .map(move |(edge, dest)| Edge {
                    id: edge.into(),
                    source: NodeId(src),
                    destination: dest.into(),
                    payload: &self.data.payloads.edges[usize::from(edge)],
                })
        })
    }

    /// Build a topology-only or typed graph from its rows.
    pub fn from_parts<NR, ER>(
        nodes: impl IntoIterator<Item = NR>,
        edges: impl IntoIterator<Item = ER>,
    ) -> Result<NR::Output, crate::GraphError>
    where
        NR: crate::GraphRows<ER, Node = N, Edge = E>,
    {
        Graph::<()>::from_parts(nodes, edges)
    }

    /// Build a topology-only or typed graph with explicit construction options.
    pub fn from_parts_with_options<NR, ER>(
        nodes: impl IntoIterator<Item = NR>,
        edges: impl IntoIterator<Item = ER>,
        options: crate::BuildOptions,
    ) -> Result<NR::Output, crate::GraphError>
    where
        NR: crate::GraphRows<ER, Node = N, Edge = E>,
    {
        Graph::<()>::from_parts_with_options(nodes, edges, options)
    }

    /// Create an empty graph with typed payloads.
    pub fn new() -> Self {
        Graph::<()>::new::<N, E>()
    }

    /// Append nodes and edges in one topology rebuild.
    pub fn extend(
        &mut self,
        nodes: impl IntoIterator<Item = N>,
        edges: impl IntoIterator<Item = (crate::NodeId, crate::NodeId, E)>,
    ) -> Result<(), crate::GraphError> {
        let nodes: Vec<_> = nodes.into_iter().collect();
        let edges: Vec<_> = edges.into_iter().collect();
        let node_count = self
            .node_count()
            .checked_add(nodes.len())
            .ok_or_else(|| crate::GraphError::message("too many nodes"))?;
        let endpoints: Vec<_> = edges.iter().map(|(src, dest, _)| (*src, *dest)).collect();
        // Release the private topology handle so a uniquely owned repo can be
        // extended without copying its existing CSR.
        drop(self.data.graph.take());
        if let Some(repo) = Arc::get_mut(&mut self.repo) {
            let result = repo.append_topology(node_count, &endpoints);
            self.data.graph = Some(Owner::Shared(Arc::new(Graph {
                repo: Arc::clone(&self.repo),
                data: (),
            })));
            result?;
            self.data.payloads.nodes.extend(nodes);
            self.data
                .payloads
                .edges
                .extend(edges.into_iter().map(|(_, _, payload)| payload));
            self.data.payloads.node_index = None;
            self.data.payloads.edge_index = None;
            self.data.outgoing = OnceLock::new();
            return Ok(());
        }
        self.data.graph = Some(Owner::Shared(Arc::new(Graph {
            repo: Arc::clone(&self.repo),
            data: (),
        })));
        let (_, mut edge_rows) = self.identities();
        for (source, dest, _) in &edges {
            edge_rows.push((crate::EdgeId(edge_rows.len()), *source, *dest));
        }
        let node_ids: Vec<_> = (0..node_count).map(crate::NodeId).collect();
        let graph = rebuild(&node_ids, &edge_rows)?;
        self.data.payloads.nodes.extend(nodes);
        self.data
            .payloads
            .edges
            .extend(edges.into_iter().map(|(_, _, payload)| payload));
        self.data.payloads.node_index = None;
        self.data.payloads.edge_index = None;
        self.replace_topology(graph);
        Ok(())
    }

    /// Append a node and return its graph-local ID.
    pub fn add_node(&mut self, payload: N) -> crate::NodeId {
        let id = crate::NodeId(self.node_count());
        self.extend([payload], []).expect("graph capacity exceeded");
        id
    }

    /// Append an edge and return its graph-local ID.
    pub fn add_edge(
        &mut self,
        source: crate::NodeId,
        destination: crate::NodeId,
        payload: E,
    ) -> Result<crate::EdgeId, crate::GraphError> {
        let id = crate::EdgeId(self.edge_count());
        self.extend([], [(source, destination, payload)])?;
        Ok(id)
    }

    /// Return the first node with this payload, or append it if absent.
    ///
    /// The first lookup indexes existing nodes. Subsequent lookups reuse that
    /// index until another mutation invalidates it. A payload's equality and
    /// hash must not change except through graph mutation methods.
    ///
    /// ```
    /// use rxgraph::Graph;
    /// let mut graph = Graph::<&str, u32>::new();
    /// let source = graph.get_or_add_node("source");
    /// let destination = graph.get_or_add_node("destination");
    /// assert_eq!(graph.get_or_add_node("source"), source);
    /// let edge = graph.get_or_add_edge(source, destination, 5)?;
    /// assert_eq!(graph.get_or_add_edge(source, destination, 5)?, edge);
    /// # Ok::<(), rxgraph::GraphError>(())
    /// ```
    pub fn get_or_add_node(&mut self, payload: N) -> NodeId
    where
        N: Hash + Eq,
    {
        let mut index = self.data.payloads.node_index.take().unwrap_or_else(|| {
            let mut index = PayloadIndex::new();
            for (id, value) in self.data.payloads.nodes.iter().enumerate() {
                let hash = index.hasher.hash_one(value);
                index.insert(hash, id, |other| self.data.payloads.nodes[other] == *value);
            }
            index
        });
        let hash = index.hasher.hash_one(&payload);
        if let Some(id) = index.find(&hash, |id| self.data.payloads.nodes[id] == payload) {
            self.data.payloads.node_index = Some(index);
            return NodeId(id);
        }
        let edge_index = self.data.payloads.edge_index.take();
        let id = self.add_node(payload);
        index.insert(hash, id.0, |_| false);
        self.data.payloads.node_index = Some(index);
        self.data.payloads.edge_index = edge_index;
        id
    }

    /// Return the first edge with these endpoints and payload, or append it.
    ///
    /// The first lookup indexes existing edges. Subsequent lookups reuse that
    /// index until another mutation invalidates it. A payload's equality and
    /// hash must not change except through graph mutation methods.
    pub fn get_or_add_edge(
        &mut self,
        source: impl Into<NodeId>,
        destination: impl Into<NodeId>,
        payload: E,
    ) -> Result<EdgeId, crate::GraphError>
    where
        E: Hash + Eq,
    {
        let (source, destination) = (source.into(), destination.into());
        if source.0 >= self.node_count() || destination.0 >= self.node_count() {
            return self.add_edge(source, destination, payload);
        }
        let mut index = self.data.payloads.edge_index.take().unwrap_or_else(|| {
            let mut index = PayloadIndex::new();
            for src in 0..self.node_count() {
                for (edge, dest) in self.repo.outgoing(NodeIndex(src as u32)) {
                    let id = usize::from(edge);
                    let value = &self.data.payloads.edges[id];
                    let key = (src, usize::from(dest), index.hasher.hash_one(value));
                    index.insert(key, id, |other| self.data.payloads.edges[other] == *value);
                }
            }
            index
        });
        let key = (source.0, destination.0, index.hasher.hash_one(&payload));
        if let Some(id) = index.find(&key, |id| self.data.payloads.edges[id] == payload) {
            self.data.payloads.edge_index = Some(index);
            return Ok(EdgeId(id));
        }
        let node_index = self.data.payloads.node_index.take();
        let result = self.add_edge(source, destination, payload);
        if let Ok(id) = result.as_ref() {
            index.insert(key, id.0, |_| false);
        }
        self.data.payloads.edge_index = Some(index);
        self.data.payloads.node_index = node_index;
        result
    }

    /// Replace a node payload, returning the previous payload if the ID exists.
    pub fn replace_node(&mut self, id: NodeId, payload: N) -> Option<N> {
        let old = self.data.payloads.nodes.get_mut(id.0)?;
        let previous = std::mem::replace(old, payload);
        self.data.payloads.node_index = None;
        Some(previous)
    }

    /// Replace an edge's endpoints and payload without changing its ID.
    pub fn replace_edge(
        &mut self,
        id: EdgeId,
        source: NodeId,
        destination: NodeId,
        payload: E,
    ) -> Result<Option<E>, crate::GraphError> {
        let (nodes, mut edges) = self.identities();
        if id.0 >= edges.len() {
            return Ok(None);
        }
        edges[id.0] = (id, source, destination);
        let graph = rebuild(&nodes, &edges)?;
        let previous = std::mem::replace(&mut self.data.payloads.edges[id.0], payload);
        self.data.payloads.edge_index = None;
        self.replace_topology(graph);
        Ok(Some(previous))
    }

    /// Remove an edge. Later edge IDs shift down by one.
    pub fn remove_edge(&mut self, id: crate::EdgeId) -> Option<E> {
        let (nodes, mut edges) = self.identities();
        if id.0 >= edges.len() {
            return None;
        }
        edges.remove(id.0);
        for (index, edge) in edges.iter_mut().enumerate() {
            edge.0 = crate::EdgeId(index);
        }
        let graph = rebuild(&nodes, &edges).expect("removing an edge preserves valid topology");
        let payload = self.data.payloads.edges.remove(id.0);
        self.data.payloads.edge_index = None;
        self.replace_topology(graph);
        Some(payload)
    }

    /// Remove a node and its incident edges. Later IDs shift down.
    pub fn remove_node(&mut self, id: crate::NodeId) -> Option<N> {
        let (nodes, mut edges) = self.identities();
        if id.0 >= nodes.len() {
            return None;
        }
        let mut keep = Vec::with_capacity(edges.len());
        edges.retain(|edge| {
            let retained = edge.1 != id && edge.2 != id;
            keep.push(retained);
            retained
        });
        for (index, edge) in edges.iter_mut().enumerate() {
            edge.0 = crate::EdgeId(index);
            if edge.1.0 > id.0 {
                edge.1.0 -= 1;
            }
            if edge.2.0 > id.0 {
                edge.2.0 -= 1;
            }
        }
        let nodes: Vec<_> = (0..nodes.len() - 1).map(crate::NodeId).collect();
        let graph = rebuild(&nodes, &edges).expect("removing a node preserves valid topology");
        let mut index = 0;
        self.data.payloads.edges.retain(|_| {
            let retained = keep[index];
            index += 1;
            retained
        });
        let payload = self.data.payloads.nodes.remove(id.0);
        self.data.payloads.node_index = None;
        self.data.payloads.edge_index = None;
        self.replace_topology(graph);
        Some(payload)
    }

    fn identities(&self) -> (Vec<NodeId>, Vec<(EdgeId, NodeId, NodeId)>) {
        let repo = &self.repo;
        let nodes: Vec<_> = (0..repo.node_count()).map(NodeId).collect();
        let mut endpoints = vec![(0, 0); repo.edge_count()];
        for source in 0..repo.node_count() {
            for (edge, destination) in repo.outgoing(NodeIndex(source as u32)) {
                endpoints[usize::from(edge)] = (source, usize::from(destination));
            }
        }
        let edges = endpoints
            .into_iter()
            .enumerate()
            .map(|(id, (src, dest))| (EdgeId(id), nodes[src], nodes[dest]))
            .collect();
        (nodes, edges)
    }

    fn replace_topology(&mut self, graph: Graph) {
        self.repo = Arc::clone(&graph.repo);
        self.data.graph = Some(Owner::Shared(Arc::new(graph)));
        self.data.outgoing = OnceLock::new();
    }
}

fn rebuild(nodes: &[NodeId], edges: &[(EdgeId, NodeId, NodeId)]) -> AnyResult<Graph> {
    Ok(Graph::from_topology_internal(
        nodes.iter().copied(),
        edges.iter().map(|(id, src, dest)| (*id, *src, *dest)),
    )?)
}

impl<P: GraphStore + Sync> Graph<Native<'_, P>>
where
    P::Node: Sync,
    P::Edge: Sync,
{
    /// Breadth-first traversal with a callback for each newly discovered node.
    /// The context is the same as in `search_with`, with unit state. Nodes are
    /// visited once globally; the starting node has no incoming callback.
    /// Return `true` to stop after including the discovered node, or `false` to continue.
    #[cfg(feature = "algorithms")]
    pub fn bfs_with(
        &self,
        start: impl Into<crate::NodeId>,
        max_depth: Option<usize>,
        mut visit: impl FnMut(&EdgeCtx<'_, '_, P::Node, P::Edge, ()>) -> bool,
    ) -> Result<Vec<NodeId>, crate::GraphError> {
        self.bfs_observe(start, max_depth, |candidate| {
            visit(&EdgeCtx::new(self, candidate, &()))
        })
    }

    /// Depth-first traversal with a callback for each newly discovered node.
    /// The context is the same as in `search_with`, with unit state. Nodes are
    /// visited once globally; the starting node has no incoming callback.
    /// Return `true` to stop after including the discovered node, or `false` to continue.
    #[cfg(feature = "algorithms")]
    pub fn dfs_with(
        &self,
        start: impl Into<crate::NodeId>,
        max_depth: Option<usize>,
        mut visit: impl FnMut(&EdgeCtx<'_, '_, P::Node, P::Edge, ()>) -> bool,
    ) -> Result<Vec<NodeId>, crate::GraphError> {
        self.dfs_observe(start, max_depth, |candidate| {
            visit(&EdgeCtx::new(self, candidate, &()))
        })
    }

    /// Search using an initial state and transition function instead of a kernel type.
    /// Each start receives a clone of `initial`; use [`Kernel`] when its initial
    /// state depends on the starting node. `options` selects BFS or DFS.
    #[allow(clippy::type_complexity)]
    pub fn search_with<S, F, X>(
        &self,
        initial: S,
        transition: F,
        options: SearchOptions,
    ) -> Result<SearchResult<'_, P::Node, P::Edge, S>, crate::SearchError<X>>
    where
        S: Clone + Send + Sync,
        X: std::error::Error + Send + Sync + 'static,
        F: Fn(&EdgeCtx<'_, '_, P::Node, P::Edge, S>) -> Result<crate::Transition<S>, X> + Sync,
    {
        self.search(ClosureKernel::new(initial, transition), options)
    }

    /// Searches with a typed kernel. Returned paths borrow the payloads.
    #[allow(clippy::type_complexity)]
    pub fn search<K>(
        &self,
        kernel: K,
        options: SearchOptions,
    ) -> Result<SearchResult<'_, P::Node, P::Edge, K::State>, crate::SearchError<K::Error>>
    where
        K: Kernel<Node = P::Node, Edge = P::Edge> + Sync,
        K::State: Send + Sync,
    {
        let (run, optimizations) = self.options(options).start();
        let result = crate::traversal::targets::search(
            super::NativeSearchAdapter {
                store: self,
                kernel: &kernel,
                materialize: super::materialize_native::<Self, K::State>,
                materialize_target: super::materialize_native_target::<Self, K::State>,
            },
            run,
            optimizations,
        )
        .map_err(crate::error::search_error)?;
        let mut stats = result.stats;
        self.data.payloads.update_stats(&mut stats);
        Ok(SearchResult {
            paths: result.paths,
            stats,
        })
    }

    /// Returns the shallowest matching path in stable start and edge order.
    #[allow(clippy::type_complexity)]
    pub fn search_first<K>(
        &self,
        kernel: K,
        options: SearchOptions,
    ) -> Result<FirstResult<'_, P::Node, P::Edge, K::State>, crate::SearchError<K::Error>>
    where
        K: Kernel<Node = P::Node, Edge = P::Edge> + Sync,
        K::State: Send + Sync,
    {
        let mut result = self.search(kernel, options.first())?;
        Ok(FirstResult {
            path: result.paths.pop(),
            stats: result.stats,
        })
    }

    /// Starts a search that evaluates and loads payloads on demand as it is pulled.
    pub fn search_batches<K>(
        &self,
        kernel: K,
        options: SearchOptions,
        batch_size: usize,
    ) -> Result<TypedSearchStream<'_, '_, P, K>, crate::GraphError>
    where
        K: Kernel<Node = P::Node, Edge = P::Edge> + Sync,
        K::State: Send + Sync,
    {
        TypedSearchStream::new(self, kernel, self.options(options), batch_size).map_err(Into::into)
    }
}

impl<P: GraphStore> GraphStore for Graph<Native<'_, P>> {
    type Node = P::Node;
    type Edge = P::Edge;

    fn dense_node_count(&self) -> Option<usize> {
        Some(self.node_count())
    }

    fn graph(&self) -> Option<&Graph> {
        Some(self.data.graph.as_ref().expect("topology is present"))
    }

    fn outgoing(&self, src: NodeId) -> Result<&[OutgoingEdge], crate::GraphError> {
        let index = self
            .resolve_node(src)
            .context("source node is out of range")?;
        let (edges, dests) = self.repo.outgoing_slice(index);
        let slots = self
            .data
            .outgoing
            .get_or_init(|| (0..self.node_count()).map(|_| OnceLock::new()).collect());
        Ok(slots[src.0].get_or_init(|| {
            edges
                .iter()
                .zip(dests)
                .map(|(&edge, &dest)| OutgoingEdge {
                    edge: edge.into(),
                    dest: dest.into(),
                })
                .collect()
        }))
    }

    fn prefetch_outgoing(&self, sources: &[NodeId]) -> Result<(), crate::GraphError> {
        if self.data.payloads.prefetches_outgoing() {
            if !sources.iter().all(|id| id.0 < self.node_count()) {
                return Err(crate::GraphError::message(
                    "prefetch source node is out of range",
                ));
            }
            self.data.payloads.prefetch_payloads(
                self.data.graph.as_ref().expect("topology is present"),
                sources,
            )?;
        }
        Ok(())
    }

    fn prefetches_outgoing(&self) -> bool {
        self.data.payloads.prefetches_outgoing()
    }

    fn update_stats(&self, stats: &mut crate::SearchStats) {
        self.data.payloads.update_stats(stats);
    }

    fn node(&self, id: NodeId) -> Result<&Self::Node, crate::GraphError> {
        self.data.payloads.node(id)
    }

    fn edge(&self, id: EdgeId) -> Result<&Self::Edge, crate::GraphError> {
        self.data.payloads.edge(id)
    }
}

/// Row storage built by [`Graph::from_parts`].
pub struct InMemoryPayloads<N, E> {
    pub(crate) nodes: Vec<N>,
    pub(crate) edges: Vec<E>,
    pub(crate) node_index: Option<PayloadIndex<u64>>,
    pub(crate) edge_index: Option<PayloadIndex<(usize, usize, u64)>>,
}

// Most hashes identify one payload, so only actual collisions need a Vec.
enum IndexBucket {
    One(usize),
    Many(Vec<usize>),
}

pub(crate) struct PayloadIndex<K> {
    hasher: RandomState,
    entries: HashMap<K, IndexBucket>,
}

impl<K: Hash + Eq> PayloadIndex<K> {
    fn new() -> Self {
        Self {
            hasher: RandomState::new(),
            entries: HashMap::new(),
        }
    }

    fn find(&self, key: &K, matches: impl Fn(usize) -> bool) -> Option<usize> {
        match self.entries.get(key)? {
            IndexBucket::One(id) => matches(*id).then_some(*id),
            IndexBucket::Many(ids) => ids.iter().copied().find(|id| matches(*id)),
        }
    }

    fn insert(&mut self, key: K, id: usize, matches: impl Fn(usize) -> bool) {
        match self.entries.entry(key) {
            Entry::Vacant(entry) => {
                entry.insert(IndexBucket::One(id));
            }
            Entry::Occupied(mut entry) => match entry.get_mut() {
                IndexBucket::One(old) if matches(*old) => *old = (*old).min(id),
                bucket @ IndexBucket::One(_) => {
                    let IndexBucket::One(old) = *bucket else {
                        unreachable!()
                    };
                    *bucket = IndexBucket::Many(vec![old, id]);
                }
                IndexBucket::Many(ids) => {
                    if let Some(old) = ids.iter_mut().find(|old| matches(**old)) {
                        *old = (*old).min(id);
                    } else {
                        ids.push(id);
                    }
                }
            },
        }
    }
}

impl<N, E> GraphStore for InMemoryPayloads<N, E> {
    type Node = N;
    type Edge = E;

    fn node(&self, id: NodeId) -> Result<&N, crate::GraphError> {
        payload_row(&self.nodes, id.0, "node")
    }

    fn edge(&self, id: EdgeId) -> Result<&E, crate::GraphError> {
        payload_row(&self.edges, id.0, "edge")
    }
}

impl<N, E> GraphStore for Arc<InMemoryPayloads<N, E>> {
    type Node = N;
    type Edge = E;

    fn node(&self, id: NodeId) -> Result<&N, crate::GraphError> {
        self.as_ref().node(id)
    }

    fn edge(&self, id: EdgeId) -> Result<&E, crate::GraphError> {
        self.as_ref().edge(id)
    }
}

impl<N, E> GraphStore for (&[N], &[E]) {
    type Node = N;
    type Edge = E;

    fn validate(&self, graph: &Graph) -> Result<(), crate::GraphError> {
        if self.0.len() != graph.node_count() {
            return Err(crate::GraphError::message(format!(
                "native node payload length {} does not match graph node count {}",
                self.0.len(),
                graph.node_count()
            )));
        }
        if self.1.len() != graph.edge_count() {
            return Err(crate::GraphError::message(format!(
                "native edge payload length {} does not match graph edge count {}",
                self.1.len(),
                graph.edge_count()
            )));
        }
        Ok(())
    }

    fn node(&self, id: NodeId) -> Result<&N, crate::GraphError> {
        payload_row(self.0, id.0, "node")
    }

    fn edge(&self, id: EdgeId) -> Result<&E, crate::GraphError> {
        payload_row(self.1, id.0, "edge")
    }
}

fn payload_row<'a, T>(rows: &'a [T], id: usize, table: &str) -> Result<&'a T, crate::GraphError> {
    match rows.get(id) {
        Some(row) => Ok(row),
        None => Err(missing_payload_row(id, table)),
    }
}

#[cold]
#[inline(never)]
fn missing_payload_row(id: usize, table: &str) -> crate::GraphError {
    None::<()>
        .with_context(|| format!("{table} row {id} is out of range"))
        .unwrap_err()
        .into()
}
