//! Native payloads attached to a graph's compact topology.

use std::marker::PhantomData;
use std::result::Result;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result as AnyResult};

use super::{EdgeCtx, FirstResult, GraphStore, Kernel, OutgoingEdge, SearchResult, StartCtx};
use crate::{
    Edge, EdgeIndex, Graph, GraphId, Node, NodeIndex, SearchOptions,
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
    graph: Owner<'a, Graph>,
    payloads: P,
    pub(super) outgoing: OutgoingRows,
    parallel: bool,
    next_node_id: u64,
    next_edge_id: u64,
}

impl<P> Graph<Native<'_, P>> {
    pub(crate) fn payloads(&self) -> &P {
        &self.data.payloads
    }

    pub(crate) fn with_native(graph: Owner<'_, Graph>, payloads: P) -> Graph<Native<'_, P>> {
        Graph {
            repo: Arc::clone(&graph.repo),
            data: Native {
                graph,
                payloads,
                outgoing: OnceLock::new(),
                parallel: true,
                next_node_id: 0,
                next_edge_id: 0,
            },
        }
    }

    pub(crate) fn serial(mut self) -> Self {
        self.data.parallel = false;
        self
    }

    fn options(&self, mut options: SearchOptions) -> SearchOptions {
        options.parallel &= self.data.parallel;
        options
    }
}

impl<P: GraphStore> Graph<Native<'_, P>> {
    /// Read a node payload by graph ID or graph-local index.
    pub fn node_at<'id>(
        &self,
        node: impl Into<crate::NodeRef<'id>>,
    ) -> Result<&P::Node, crate::GraphError> {
        let node = node.into();
        let index = self
            .resolve_node(node.as_ref())
            .ok_or_else(|| crate::GraphError::message(format!("unknown node {node}")))?;
        self.data.payloads.node(index)
    }

    /// Read an edge payload by graph ID or graph-local index.
    pub fn edge_at<'id>(
        &self,
        edge: impl Into<crate::EdgeRef<'id>>,
    ) -> Result<&P::Edge, crate::GraphError> {
        let edge = edge.into();
        let index = self
            .resolve_edge(edge.as_ref())
            .ok_or_else(|| crate::GraphError::message(format!("unknown edge {edge}")))?;
        self.data.payloads.edge(index)
    }

    /// Iterate over node IDs and payloads in input order. Payloads are loaded on demand.
    pub fn nodes(
        &self,
    ) -> impl Iterator<Item = Result<Node<'_, &P::Node>, crate::GraphError>> + '_ {
        (0..self.node_count()).map(|id| {
            Ok(Node {
                id: self
                    .repo
                    .external_node(NodeIndex(id as u32))
                    .expect("valid node ID"),
                payload: self.data.payloads.node(NodeIndex(id as u32))?,
            })
        })
    }

    /// Iterate over edge IDs, endpoints and payloads, grouped by source node.
    /// Payloads are loaded on demand.
    pub fn edges(
        &self,
    ) -> impl Iterator<Item = Result<Edge<'_, &P::Edge>, crate::GraphError>> + '_ {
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
                        payload: self.data.payloads.edge(edge)?,
                    })
                })
        })
    }
}

impl Graph {
    /// Creates an empty graph for typed node and edge payloads.
    ///
    /// IDs may be integers or strings. The first node establishes the ID type.
    pub fn new<N, E>() -> Result<Graph<Native<'static, InMemoryPayloads<N, E>>>, crate::GraphError>
    {
        Self::from_parts([] as [(u64, N); 0], [] as [(u64, u64, u64, E); 0])
    }

    /// Builds topology and typed payload storage from node and edge rows.
    ///
    /// Nodes are `(id, payload)`; edges are `(id, source, destination, payload)`.
    /// Payloads are moved into graph-local row order. ID validation is shared
    /// with [`Graph::from_parts`].
    pub(crate) fn from_parts_typed<'id, I: Into<GraphId<'id>>, N, E>(
        nodes: impl IntoIterator<Item = (I, N)>,
        edges: impl IntoIterator<Item = (I, I, I, E)>,
    ) -> Result<Graph<Native<'static, InMemoryPayloads<N, E>>>, crate::GraphError> {
        let nodes = nodes.into_iter();
        let edges = edges.into_iter();
        let mut payloads = InMemoryPayloads {
            nodes: Vec::with_capacity(nodes.size_hint().0),
            edges: Vec::with_capacity(edges.size_hint().0),
        };
        let graph = Graph::from_topology_internal(
            nodes.map(|(id, payload)| {
                payloads.nodes.push(payload);
                id
            }),
            edges.map(|(id, src, dest, payload)| {
                payloads.edges.push(payload);
                (id, src, dest)
            }),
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

impl<N, E> Graph<Native<'static, InMemoryPayloads<N, E>>> {
    /// Add a node and return its external ID.
    ///
    /// Pass `None` to generate an ID, or `Some(id)` to choose one. An existing
    /// ID replaces that node's payload. Generated IDs follow the graph's ID
    /// type: integers for a new graph, or strings for a string-ID graph.
    ///
    /// # Panics
    ///
    /// Panics if the supplied ID has the wrong type for this graph or the
    /// generated ID space is exhausted.
    pub fn add_node(&mut self, id: Option<GraphId<'static>>, payload: N) -> GraphId<'static> {
        let (mut nodes, edges) = self.identities();
        let id = if let Some(id) = id {
            id
        } else {
            let strings = matches!(nodes.first(), Some(GraphId::Str(_)));
            loop {
                let number = self.data.next_node_id;
                self.data.next_node_id = number.checked_add(1).expect("node ID space exhausted");
                let id = if strings {
                    GraphId::Str(number.to_string().into())
                } else {
                    GraphId::U64(number)
                };
                if self.repo.internal_node(id.as_ref()).is_none() {
                    break id;
                }
            }
        };
        let existing = nodes.iter().position(|node| *node == id);
        if existing.is_none() {
            nodes.push(id.clone());
        }
        let graph = rebuild(&nodes, &edges).expect("invalid node ID or graph capacity exceeded");
        if let Some(index) = existing {
            self.data.payloads.nodes[index] = payload;
        } else {
            self.data.payloads.nodes.push(payload);
        }
        self.replace_topology(graph);
        id
    }

    /// Add an edge and return its external ID.
    ///
    /// Pass `None` to generate an ID, or `Some(id)` to choose one. An existing
    /// edge ID updates that edge's endpoints and payload. Both endpoints must
    /// exist, and explicit IDs must use the graph's ID type.
    pub fn add_edge<'id>(
        &mut self,
        id: Option<GraphId<'static>>,
        source: impl Into<GraphId<'id>>,
        destination: impl Into<GraphId<'id>>,
        payload: E,
    ) -> Result<GraphId<'static>, crate::GraphError> {
        let (nodes, mut edges) = self.identities();
        let source = source.into().into_owned();
        let destination = destination.into().into_owned();
        if self.repo.internal_node(source.as_ref()).is_none() {
            return Err(crate::GraphError::invalid_input(anyhow::anyhow!(
                "unknown source node {source}"
            )));
        }
        if self.repo.internal_node(destination.as_ref()).is_none() {
            return Err(crate::GraphError::invalid_input(anyhow::anyhow!(
                "unknown destination node {destination}"
            )));
        }
        let id = if let Some(id) = id {
            id
        } else {
            let strings = matches!(nodes.first(), Some(GraphId::Str(_)));
            // Existing graphs can have densely populated, caller-supplied IDs.
            // Start after their maximum instead of repeatedly scanning from zero.
            let max_id = edges
                .iter()
                .filter_map(|(id, _, _)| match id {
                    GraphId::U64(id) => Some(*id),
                    GraphId::Str(id) => id.parse::<u64>().ok(),
                })
                .max();
            if let Some(next) = max_id.and_then(|id| id.checked_add(1)) {
                self.data.next_edge_id = self.data.next_edge_id.max(next);
            }
            loop {
                let number = self.data.next_edge_id;
                let id = if strings {
                    GraphId::Str(number.to_string().into())
                } else {
                    GraphId::U64(number)
                };
                if !edges.iter().any(|edge| edge.0 == id) {
                    self.data.next_edge_id = number.saturating_add(1);
                    break id;
                }
                self.data.next_edge_id = number.checked_add(1).ok_or_else(|| {
                    crate::GraphError::invalid_input(anyhow::anyhow!("edge ID space exhausted"))
                })?;
            }
        };
        let existing = edges.iter().position(|edge| edge.0 == id);
        if let Some(index) = existing {
            edges[index] = (id.clone(), source, destination);
        } else {
            edges.push((id.clone(), source, destination));
        }
        let graph = rebuild(&nodes, &edges)?;
        if let Some(index) = existing {
            self.data.payloads.edges[index] = payload;
        } else {
            self.data.payloads.edges.push(payload);
        }
        self.replace_topology(graph);
        Ok(id)
    }

    /// Remove an edge and return its payload.
    pub fn remove_edge<'id>(
        &mut self,
        id: impl Into<GraphId<'id>>,
    ) -> Result<Option<E>, crate::GraphError> {
        let id = id.into();
        let (nodes, mut edges) = self.identities();
        let Some(index) = edges.iter().position(|edge| edge.0 == id) else {
            return Ok(None);
        };
        edges.remove(index);
        let graph = rebuild(&nodes, &edges)?;
        let payload = self.data.payloads.edges.remove(index);
        self.replace_topology(graph);
        Ok(Some(payload))
    }

    /// Remove a node and all its incident edges, returning the node payload.
    pub fn remove_node<'id>(
        &mut self,
        id: impl Into<GraphId<'id>>,
    ) -> Result<Option<N>, crate::GraphError> {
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
        self.data.payloads.edges.retain(|_| {
            let retained = keep[index];
            index += 1;
            retained
        });
        let payload = self.data.payloads.nodes.remove(node_index);
        self.replace_topology(graph);
        Ok(Some(payload))
    }

    fn identities(
        &self,
    ) -> (
        Vec<GraphId<'static>>,
        Vec<(GraphId<'static>, GraphId<'static>, GraphId<'static>)>,
    ) {
        let repo = &self.repo;
        let nodes: Vec<_> = (0..repo.node_count())
            .map(|id| {
                repo.external_node(NodeIndex(id as u32))
                    .unwrap()
                    .into_owned()
            })
            .collect();
        let mut endpoints = vec![(0, 0); repo.edge_count()];
        for source in 0..repo.node_count() {
            for (edge, destination) in repo.outgoing(NodeIndex(source as u32)) {
                endpoints[usize::from(edge)] = (source, usize::from(destination));
            }
        }
        let edges = endpoints
            .into_iter()
            .enumerate()
            .map(|(id, (src, dest))| {
                (
                    repo.external_edge(EdgeIndex(id as u32))
                        .unwrap()
                        .into_owned(),
                    nodes[src].clone(),
                    nodes[dest].clone(),
                )
            })
            .collect();
        (nodes, edges)
    }

    fn replace_topology(&mut self, graph: Graph) {
        self.repo = Arc::clone(&graph.repo);
        self.data.graph = Owner::Shared(Arc::new(graph));
        self.data.outgoing = OnceLock::new();
    }
}

fn rebuild(
    nodes: &[GraphId<'static>],
    edges: &[(GraphId<'static>, GraphId<'static>, GraphId<'static>)],
) -> AnyResult<Graph> {
    Ok(Graph::from_topology_internal(
        nodes.iter().map(GraphId::as_ref),
        edges
            .iter()
            .map(|(id, src, dest)| (id.as_ref(), src.as_ref(), dest.as_ref())),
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
    pub fn bfs_with<'id>(
        &self,
        start: impl Into<crate::NodeRef<'id>>,
        max_depth: Option<usize>,
        mut visit: impl FnMut(&EdgeCtx<'_, '_, P::Node, P::Edge, ()>),
    ) -> Result<Vec<GraphId<'_>>, crate::GraphError> {
        self.bfs_observe(start, max_depth, |candidate| {
            visit(&EdgeCtx::new(self, candidate, &()));
        })
    }

    /// Depth-first traversal with a callback for each newly discovered node.
    /// The context is the same as in `search_with`, with unit state. Nodes are
    /// visited once globally; the starting node has no incoming callback.
    pub fn dfs_with<'id>(
        &self,
        start: impl Into<crate::NodeRef<'id>>,
        max_depth: Option<usize>,
        mut visit: impl FnMut(&EdgeCtx<'_, '_, P::Node, P::Edge, ()>),
    ) -> Result<Vec<GraphId<'_>>, crate::GraphError> {
        self.dfs_observe(start, max_depth, |candidate| {
            visit(&EdgeCtx::new(self, candidate, &()));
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
                materialize_lazy: super::materialize_native_lazy::<Self, K::State>,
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
        Some(&self.data.graph)
    }

    fn node_index(&self, external: GraphId<'_>) -> Result<Option<NodeIndex>, crate::GraphError> {
        Ok(self.repo.internal_node(external))
    }

    fn external_node(&self, internal: NodeIndex) -> Result<Option<GraphId<'_>>, crate::GraphError> {
        Ok(self.repo.external_node(internal))
    }

    fn external_edge(&self, internal: EdgeIndex) -> Result<Option<GraphId<'_>>, crate::GraphError> {
        Ok(self.repo.external_edge(internal))
    }

    fn outgoing(&self, src: NodeIndex) -> Result<&[OutgoingEdge], crate::GraphError> {
        let (edges, dests) = self
            .outgoing_columns(src)
            .context("source node is out of range")?;
        // Only callers explicitly requesting row-shaped adjacency allocate this cache.
        let slots = self
            .data
            .outgoing
            .get_or_init(|| (0..self.node_count()).map(|_| OnceLock::new()).collect());
        Ok(slots[usize::from(src)].get_or_init(|| {
            edges
                .iter()
                .zip(dests)
                .map(|(&edge, &dest)| OutgoingEdge { edge, dest })
                .collect()
        }))
    }

    fn outgoing_columns(&self, src: NodeIndex) -> Option<(&[EdgeIndex], &[NodeIndex])> {
        ((usize::from(src)) < self.node_count()).then(|| self.repo.outgoing_slice(src))
    }

    fn prefetch_outgoing(&self, sources: &[NodeIndex]) -> Result<(), crate::GraphError> {
        if self.data.payloads.prefetches_outgoing() {
            if !sources
                .iter()
                .all(|&id| (usize::from(id)) < self.node_count())
            {
                return Err(crate::GraphError::message(
                    "prefetch source node is out of range",
                ));
            }
            self.data
                .payloads
                .prefetch_payloads(&self.data.graph, sources)?;
        }
        Ok(())
    }

    fn prefetches_outgoing(&self) -> bool {
        self.data.payloads.prefetches_outgoing()
    }

    fn update_stats(&self, stats: &mut crate::SearchStats) {
        self.data.payloads.update_stats(stats);
    }

    fn node(&self, id: NodeIndex) -> Result<&Self::Node, crate::GraphError> {
        self.data.payloads.node(id)
    }

    fn edge(&self, id: EdgeIndex) -> Result<&Self::Edge, crate::GraphError> {
        self.data.payloads.edge(id)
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

    fn node(&self, id: NodeIndex) -> Result<&N, crate::GraphError> {
        payload_row(&self.nodes, id.0, "node")
    }

    fn edge(&self, id: EdgeIndex) -> Result<&E, crate::GraphError> {
        payload_row(&self.edges, id.0, "edge")
    }
}

impl<N, E> GraphStore for Arc<InMemoryPayloads<N, E>> {
    type Node = N;
    type Edge = E;

    fn node(&self, id: NodeIndex) -> Result<&N, crate::GraphError> {
        self.as_ref().node(id)
    }

    fn edge(&self, id: EdgeIndex) -> Result<&E, crate::GraphError> {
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

    fn node(&self, id: NodeIndex) -> Result<&N, crate::GraphError> {
        payload_row(self.0, id.0, "node")
    }

    fn edge(&self, id: EdgeIndex) -> Result<&E, crate::GraphError> {
        payload_row(self.1, id.0, "edge")
    }
}

fn payload_row<'a, T>(rows: &'a [T], id: u32, table: &str) -> Result<&'a T, crate::GraphError> {
    rows.get(id as usize)
        .with_context(|| format!("{table} row {id} is out of range"))
        .map_err(Into::into)
}
