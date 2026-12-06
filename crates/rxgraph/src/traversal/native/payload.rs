//! Native payloads attached to a graph's compact topology.

use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, ensure};

use super::{FirstResult, GraphStore, Kernel, OutgoingEdge, SearchResult};
use crate::{
    EdgeId, Graph, GraphId, NodeId, OwnedGraphId, SearchOptions,
    traversal::{ownership::Owner, stream::PayloadSearchStream},
};

type OutgoingRows = OnceLock<Vec<OnceLock<Vec<OutgoingEdge>>>>;

/// A graph with typed node and edge payloads.
///
/// Construct one with [`Graph::from_parts`], [`Graph::from_parquet_lazy`], or
/// attach a [`GraphStore`] to existing topology with [`Graph::with_store`].
pub struct PayloadGraph<'a, P> {
    graph: Owner<'a, Graph>,
    payloads: P,
    pub(super) outgoing: OutgoingRows,
    parallel: bool,
}

impl<P> PayloadGraph<'_, P> {
    /// The graph's topology, including ID lookups and topology algorithms.
    pub fn topology(&self) -> &Graph {
        &self.graph
    }

    /// The payload provider, for direct row access.
    pub fn payloads(&self) -> &P {
        &self.payloads
    }

    pub(crate) fn new(graph: Owner<'_, Graph>, payloads: P) -> PayloadGraph<'_, P> {
        PayloadGraph {
            graph,
            payloads,
            outgoing: OnceLock::new(),
            parallel: true,
        }
    }

    pub(crate) fn serial(mut self) -> Self {
        self.parallel = false;
        self
    }

    fn options(&self, mut options: SearchOptions) -> SearchOptions {
        options.parallel &= self.parallel;
        options
    }
}

impl Graph {
    /// Builds topology and typed payload storage from node and edge rows.
    ///
    /// Nodes are `(id, payload)`; edges are `(id, source, destination, payload)`.
    /// Payloads are moved into graph-local row order. ID validation is shared
    /// with [`Graph::from_topology`].
    pub fn from_parts<'id, I: Into<GraphId<'id>>, N, E>(
        nodes: impl IntoIterator<Item = (I, N)>,
        edges: impl IntoIterator<Item = (I, I, I, E)>,
    ) -> Result<PayloadGraph<'static, InMemoryPayloads<N, E>>> {
        let nodes = nodes.into_iter();
        let edges = edges.into_iter();
        let mut payloads = InMemoryPayloads {
            nodes: Vec::with_capacity(nodes.size_hint().0),
            edges: Vec::with_capacity(edges.size_hint().0),
        };
        let graph = Graph::from_topology(
            nodes.map(|(id, payload)| {
                payloads.nodes.push(payload);
                id
            }),
            edges.map(|(id, src, dest, payload)| {
                payloads.edges.push(payload);
                (id, src, dest)
            }),
        )?;
        Ok(PayloadGraph::new(Owner::Shared(Arc::new(graph)), payloads))
    }

    /// Attaches a provider indexed by this graph's internal node and edge IDs.
    pub fn with_store<P: GraphStore>(&self, payloads: P) -> PayloadGraph<'_, P> {
        PayloadGraph::new(Owner::Borrowed(self), payloads)
    }

    /// Borrows node and edge payload slices in the graph's input row order.
    pub fn with_payloads<'a, N, E>(
        &'a self,
        nodes: &'a [N],
        edges: &'a [E],
    ) -> Result<PayloadGraph<'a, (&'a [N], &'a [E])>> {
        ensure!(
            nodes.len() == self.node_count(),
            "native node payload length {} does not match graph node count {}",
            nodes.len(),
            self.node_count()
        );
        ensure!(
            edges.len() == self.edge_count(),
            "native edge payload length {} does not match graph edge count {}",
            edges.len(),
            self.edge_count()
        );
        Ok(self.with_store((nodes, edges)))
    }
}

impl<N, E> PayloadGraph<'static, InMemoryPayloads<N, E>> {
    /// Add a node with a unique external ID.
    pub fn add_node(&mut self, id: impl Into<OwnedGraphId>, payload: N) -> Result<()> {
        let (mut nodes, edges) = self.identities();
        nodes.push(id.into());
        let graph = rebuild(&nodes, &edges)?;
        self.payloads.nodes.push(payload);
        self.replace_topology(graph);
        Ok(())
    }

    /// Add an edge between existing nodes with a unique external edge ID.
    pub fn add_edge(
        &mut self,
        id: impl Into<OwnedGraphId>,
        source: impl Into<OwnedGraphId>,
        destination: impl Into<OwnedGraphId>,
        payload: E,
    ) -> Result<()> {
        let (nodes, mut edges) = self.identities();
        edges.push((id.into(), source.into(), destination.into()));
        let graph = rebuild(&nodes, &edges)?;
        self.payloads.edges.push(payload);
        self.replace_topology(graph);
        Ok(())
    }

    /// Remove an edge and return its payload.
    pub fn remove_edge(&mut self, id: impl Into<OwnedGraphId>) -> Result<Option<E>> {
        let id = id.into();
        let (nodes, mut edges) = self.identities();
        let Some(index) = edges.iter().position(|edge| edge.0 == id) else {
            return Ok(None);
        };
        edges.remove(index);
        let graph = rebuild(&nodes, &edges)?;
        let payload = self.payloads.edges.remove(index);
        self.replace_topology(graph);
        Ok(Some(payload))
    }

    /// Remove a node and all its incident edges, returning the node payload.
    pub fn remove_node(&mut self, id: impl Into<OwnedGraphId>) -> Result<Option<N>> {
        let id = id.into();
        let (mut nodes, mut edges) = self.identities();
        let Some(node_index) = nodes.iter().position(|node| *node == id) else {
            return Ok(None);
        };
        nodes.remove(node_index);
        let mut keep = Vec::with_capacity(edges.len());
        edges.retain(|edge| {
            let retained = edge.1 != id && edge.2 != id;
            keep.push(retained);
            retained
        });
        let graph = rebuild(&nodes, &edges)?;
        let mut index = 0;
        self.payloads.edges.retain(|_| {
            let retained = keep[index];
            index += 1;
            retained
        });
        let payload = self.payloads.nodes.remove(node_index);
        self.replace_topology(graph);
        Ok(Some(payload))
    }

    fn identities(
        &self,
    ) -> (
        Vec<OwnedGraphId>,
        Vec<(OwnedGraphId, OwnedGraphId, OwnedGraphId)>,
    ) {
        let repo = &self.graph.repo;
        let nodes: Vec<_> = (0..repo.node_count())
            .map(|id| repo.external_node(id as NodeId).unwrap().into_owned())
            .collect();
        let mut endpoints = vec![(0, 0); repo.edge_count()];
        for source in 0..repo.node_count() {
            for (edge, destination) in repo.outgoing(source as NodeId) {
                endpoints[edge as usize] = (source, destination as usize);
            }
        }
        let edges = endpoints
            .into_iter()
            .enumerate()
            .map(|(id, (src, dest))| {
                (
                    repo.external_edge(id as EdgeId).unwrap().into_owned(),
                    nodes[src].clone(),
                    nodes[dest].clone(),
                )
            })
            .collect();
        (nodes, edges)
    }

    fn replace_topology(&mut self, graph: Graph) {
        self.graph = Owner::Shared(Arc::new(graph));
        self.outgoing = OnceLock::new();
    }
}

fn rebuild(
    nodes: &[OwnedGraphId],
    edges: &[(OwnedGraphId, OwnedGraphId, OwnedGraphId)],
) -> Result<Graph> {
    Graph::from_topology(
        nodes.iter().map(OwnedGraphId::as_ref),
        edges
            .iter()
            .map(|(id, src, dest)| (id.as_ref(), src.as_ref(), dest.as_ref())),
    )
}

impl<P: GraphStore + Sync> PayloadGraph<'_, P>
where
    P::Node: Sync,
    P::Edge: Sync,
{
    /// Searches with a typed kernel. Returned paths borrow the payloads.
    pub fn search<K>(
        &self,
        kernel: K,
        options: SearchOptions,
    ) -> Result<SearchResult<'_, P::Node, P::Edge, K::State>>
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
                materialize_lazy: super::materialize_native_lazy::<Self, K::State>,
            },
            run,
            optimizations,
        )?;
        let mut stats = result.stats;
        self.payloads.update_stats(&mut stats);
        Ok(SearchResult {
            paths: result.paths,
            stats,
        })
    }

    /// Returns the shallowest matching path in stable start and edge order.
    pub fn search_first<K>(
        &self,
        kernel: K,
        options: SearchOptions,
    ) -> Result<FirstResult<'_, P::Node, P::Edge, K::State>>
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
    ) -> Result<PayloadSearchStream<'_, '_, P, K>>
    where
        K: Kernel<Node = P::Node, Edge = P::Edge> + Sync,
        K::State: Send + Sync,
    {
        PayloadSearchStream::new(self, kernel, self.options(options), batch_size)
    }
}

impl<P: GraphStore> GraphStore for PayloadGraph<'_, P> {
    type Node = P::Node;
    type Edge = P::Edge;

    fn dense_node_count(&self) -> Option<usize> {
        Some(self.graph.node_count())
    }

    fn graph(&self) -> Option<&Graph> {
        Some(&self.graph)
    }

    fn resolve_node(&self, external: GraphId<'_>) -> Result<Option<NodeId>> {
        Ok(self.graph.repo.internal_node(external))
    }

    fn external_node(&self, internal: NodeId) -> Result<Option<GraphId<'_>>> {
        Ok(self.graph.repo.external_node(internal))
    }

    fn external_edge(&self, internal: EdgeId) -> Result<Option<GraphId<'_>>> {
        Ok(self.graph.repo.external_edge(internal))
    }

    fn outgoing(&self, src: NodeId) -> Result<&[OutgoingEdge]> {
        let (edges, dests) = self
            .outgoing_columns(src)
            .context("source node is out of range")?;
        // Only callers explicitly requesting row-shaped adjacency allocate this cache.
        let slots = self.outgoing.get_or_init(|| {
            (0..self.graph.node_count())
                .map(|_| OnceLock::new())
                .collect()
        });
        Ok(slots[src as usize].get_or_init(|| {
            edges
                .iter()
                .zip(dests)
                .map(|(&edge, &dest)| OutgoingEdge { edge, dest })
                .collect()
        }))
    }

    fn outgoing_columns(&self, src: NodeId) -> Option<(&[EdgeId], &[NodeId])> {
        ((src as usize) < self.graph.node_count()).then(|| self.graph.repo.outgoing_slice(src))
    }

    fn prefetch_outgoing(&self, sources: &[NodeId]) -> Result<()> {
        if self.payloads.prefetches_outgoing() {
            ensure!(
                sources
                    .iter()
                    .all(|&id| (id as usize) < self.graph.node_count()),
                "prefetch source node is out of range"
            );
            self.payloads.prefetch_payloads(&self.graph, sources)?;
        }
        Ok(())
    }

    fn prefetches_outgoing(&self) -> bool {
        self.payloads.prefetches_outgoing()
    }

    fn update_stats(&self, stats: &mut crate::SearchStats) {
        self.payloads.update_stats(stats);
    }

    fn node(&self, id: NodeId) -> Result<&Self::Node> {
        self.payloads.node(id)
    }

    fn edge(&self, id: EdgeId) -> Result<&Self::Edge> {
        self.payloads.edge(id)
    }
}

/// Row storage built by [`Graph::from_parts`].
pub struct InMemoryPayloads<N, E> {
    pub(crate) nodes: Vec<N>,
    pub(crate) edges: Vec<E>,
}

impl<N, E> GraphStore for InMemoryPayloads<N, E> {
    type Node = N;
    type Edge = E;

    fn node(&self, id: NodeId) -> Result<&N> {
        payload_row(&self.nodes, id, "node")
    }

    fn edge(&self, id: EdgeId) -> Result<&E> {
        payload_row(&self.edges, id, "edge")
    }
}

impl<N, E> GraphStore for Arc<InMemoryPayloads<N, E>> {
    type Node = N;
    type Edge = E;

    fn node(&self, id: NodeId) -> Result<&N> {
        self.as_ref().node(id)
    }

    fn edge(&self, id: EdgeId) -> Result<&E> {
        self.as_ref().edge(id)
    }
}

impl<N, E> GraphStore for (&[N], &[E]) {
    type Node = N;
    type Edge = E;

    fn node(&self, id: NodeId) -> Result<&N> {
        payload_row(self.0, id, "node")
    }

    fn edge(&self, id: EdgeId) -> Result<&E> {
        payload_row(self.1, id, "edge")
    }
}

fn payload_row<'a, T>(rows: &'a [T], id: u32, table: &str) -> Result<&'a T> {
    rows.get(id as usize)
        .with_context(|| format!("{table} row {id} is out of range"))
}
