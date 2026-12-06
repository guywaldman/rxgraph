//! Native payloads attached to a graph's compact topology.

use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, ensure};

use super::{FirstResult, GraphStore, Kernel, OutgoingEdge, SearchResult};
use crate::{
    EdgeId, Graph, GraphId, NodeId, SearchOptions, SearchStats,
    traversal::{ownership::Owner, stream::PayloadSearchStream},
};

/// Typed payloads indexed by a graph's internal row IDs.
///
/// A store may load on demand. Value references remain valid for the borrow of
/// the store, including while returned paths retain them. Returning a missing
/// row should be an error.
pub trait PayloadStore {
    type Node;
    type Edge;

    fn node(&self, id: NodeId) -> Result<&Self::Node>;
    fn edge(&self, id: EdgeId) -> Result<&Self::Edge>;

    /// Whether the engine should ask this store to preload frontier payloads.
    fn prefetches(&self) -> bool {
        false
    }

    /// Preloads some or all of these rows. A lookup must also work independently.
    fn prefetch(&self, _batch: PayloadBatch<'_>) -> Result<()> {
        Ok(())
    }

    /// Adds provider-specific counters to the traversal statistics.
    /// A provider shared by multiple searches can report cumulative totals.
    fn update_stats(&self, _stats: &mut SearchStats) {}
}

/// The payload rows available to prefetch for an outgoing frontier.
///
/// Rows can occur more than once. Providers can choose which rows to load
/// together and skip values they already have.
pub struct PayloadBatch<'a> {
    graph: &'a Graph,
    sources: &'a [NodeId],
}

impl PayloadBatch<'_> {
    pub fn nodes(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.sources.iter().copied().flat_map(|src| {
            let (_, dests) = self.graph.repo.outgoing_slice(src);
            std::iter::once(src).chain(dests.iter().copied())
        })
    }

    pub fn edges(&self) -> impl Iterator<Item = EdgeId> + '_ {
        self.sources
            .iter()
            .flat_map(|&src| self.graph.repo.outgoing_slice(src).0.iter().copied())
    }
}

type OutgoingRows = OnceLock<Vec<OnceLock<Vec<OutgoingEdge>>>>;

/// A graph with typed node and edge payloads.
///
/// Construct one with [`Graph::from_rows`], [`Graph::from_parquet_lazy`], or
/// attach a [`PayloadStore`] to existing topology with [`Graph::with_payload_store`].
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
    /// with [`Graph::from_edges`].
    pub fn from_rows<'id, I: Into<GraphId<'id>>, N, E>(
        nodes: impl IntoIterator<Item = (I, N)>,
        edges: impl IntoIterator<Item = (I, I, I, E)>,
    ) -> Result<PayloadGraph<'static, InMemoryPayloads<N, E>>> {
        let nodes = nodes.into_iter();
        let edges = edges.into_iter();
        let mut payloads = InMemoryPayloads {
            nodes: Vec::with_capacity(nodes.size_hint().0),
            edges: Vec::with_capacity(edges.size_hint().0),
        };
        let graph = Graph::from_edges(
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
    pub fn with_payload_store<P: PayloadStore>(&self, payloads: P) -> PayloadGraph<'_, P> {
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
        Ok(self.with_payload_store((nodes, edges)))
    }
}

impl<P: PayloadStore + Sync> PayloadGraph<'_, P>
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

impl<P: PayloadStore> GraphStore for PayloadGraph<'_, P> {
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
        if self.payloads.prefetches() {
            ensure!(
                sources
                    .iter()
                    .all(|&id| (id as usize) < self.graph.node_count()),
                "prefetch source node is out of range"
            );
            self.payloads.prefetch(PayloadBatch {
                graph: &self.graph,
                sources,
            })?;
        }
        Ok(())
    }

    fn prefetches_outgoing(&self) -> bool {
        self.payloads.prefetches()
    }

    fn node(&self, id: NodeId) -> Result<&Self::Node> {
        self.payloads.node(id)
    }

    fn edge(&self, id: EdgeId) -> Result<&Self::Edge> {
        self.payloads.edge(id)
    }
}

/// Row storage built by [`Graph::from_rows`].
pub struct InMemoryPayloads<N, E> {
    pub(crate) nodes: Vec<N>,
    pub(crate) edges: Vec<E>,
}

impl<N, E> PayloadStore for InMemoryPayloads<N, E> {
    type Node = N;
    type Edge = E;

    fn node(&self, id: NodeId) -> Result<&N> {
        payload_row(&self.nodes, id, "node")
    }

    fn edge(&self, id: EdgeId) -> Result<&E> {
        payload_row(&self.edges, id, "edge")
    }
}

impl<N, E> PayloadStore for Arc<InMemoryPayloads<N, E>> {
    type Node = N;
    type Edge = E;

    fn node(&self, id: NodeId) -> Result<&N> {
        self.as_ref().node(id)
    }

    fn edge(&self, id: EdgeId) -> Result<&E> {
        self.as_ref().edge(id)
    }
}

impl<N, E> PayloadStore for (&[N], &[E]) {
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
