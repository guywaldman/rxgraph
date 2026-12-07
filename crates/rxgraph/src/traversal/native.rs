//! Typed payloads and kernels for graph traversal.
//!
//! A custom [`GraphStore`] can provide adjacency as well as payloads.

use std::result::Result;
mod implicit;
mod payload;

pub use super::stream::{NativeSearchStream, TypedSearchStream};
pub use super::typed::ParquetPayloads;
pub use implicit::ImplicitGraph;
pub use payload::{InMemoryPayloads, Native};
use std::borrow::Cow;

use anyhow::{Context, Result as AnyResult};

use crate::{
    graph::{Edge, EdgeIndex, EdgeRef, Graph, GraphId, Node, NodeIndex, NodeRef},
    traversal::{
        SearchOptions, SearchStats, Transition,
        engine::{self, Candidate, PathEntry, SearchAdapter},
    },
};

type StoreRef<'a, N, E> = &'a dyn GraphStore<Node = N, Edge = E>;

impl Graph {
    /// Iterate over node IDs and payloads in input order.
    pub fn nodes(
        &self,
    ) -> impl Iterator<Item = Result<Node<'_, super::ArrowRow<'_>>, crate::GraphError>> + '_ {
        (0..self.node_count()).map(|id| {
            Ok(Node {
                id: self
                    .repo
                    .external_node(NodeIndex(id as u32))
                    .expect("valid node ID"),
                payload: self.node_at(NodeIndex(id as u32))?,
            })
        })
    }

    /// Iterate over edge IDs, endpoints and payloads, grouped by source node.
    pub fn edges(
        &self,
    ) -> impl Iterator<Item = Result<Edge<'_, super::ArrowRow<'_>>, crate::GraphError>> + '_ {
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
                        payload: self.edge_at(edge)?,
                    })
                })
        })
    }

    /// Read an in-memory node payload by graph ID or index.
    pub fn node_at<'id>(
        &self,
        node: impl Into<NodeRef<'id>>,
    ) -> Result<super::ArrowRow<'_>, crate::GraphError> {
        let node = node.into();
        let index = self
            .resolve_node(node.as_ref())
            .ok_or_else(|| crate::GraphError::message(format!("unknown node {node}")))?;
        Ok(super::ArrowRow::new(
            self.node_payloads(),
            usize::from(index),
        ))
    }

    /// Read an in-memory edge payload by graph ID or index.
    pub fn edge_at<'id>(
        &self,
        edge: impl Into<EdgeRef<'id>>,
    ) -> Result<super::ArrowRow<'_>, crate::GraphError> {
        let edge = edge.into();
        let index = self
            .resolve_edge(edge.as_ref())
            .ok_or_else(|| crate::GraphError::message(format!("unknown edge {edge}")))?;
        Ok(super::ArrowRow::new(
            self.edge_payloads(),
            usize::from(index),
        ))
    }
}

/// A graph storage backend for native kernels.
///
/// Implement `node` and `edge` to provide payloads. A standalone store
/// also implements `outgoing` and can generate adjacency on demand.
/// Attach a store to an existing graph with `Graph::with_store` to reuse
/// the graph's topology. Returned payloads must remain valid while borrowed.
pub trait GraphStore {
    /// Native node payload.
    type Node;
    /// Native edge payload.
    type Edge;

    /// Validate a store before attaching it to an existing graph.
    fn validate(&self, _graph: &Graph) -> Result<(), crate::GraphError> {
        Ok(())
    }

    /// Resolve a start ID. The default accepts numeric row IDs and checks the dense
    /// node count when available. Override this for labels or sparse ID validation.
    fn node_index(&self, external: GraphId<'_>) -> Result<Option<NodeIndex>, crate::GraphError> {
        let GraphId::U64(id) = external else {
            return Ok(None);
        };
        Ok(NodeIndex::try_from(id).ok().filter(|&id| {
            self.dense_node_count()
                .is_none_or(|count| (usize::from(id)) < count)
        }))
    }

    /// Resolve an external edge ID. Graph-backed stores use the graph lookup;
    /// standalone stores must override this to support external edge IDs.
    fn edge_index(&self, external: GraphId<'_>) -> Result<Option<EdgeIndex>, crate::GraphError> {
        Ok(self
            .graph()
            .and_then(|graph| graph.resolve_edge(EdgeRef::Id(external))))
    }

    /// External node ID for materialized paths, if the backend exposes one.
    fn external_node(
        &self,
        _internal: NodeIndex,
    ) -> Result<Option<GraphId<'_>>, crate::GraphError> {
        Ok(None)
    }

    /// External edge ID for materialized paths, if the backend exposes one.
    fn external_edge(
        &self,
        _internal: EdgeIndex,
    ) -> Result<Option<GraphId<'_>>, crate::GraphError> {
        Ok(None)
    }

    /// Dense internal ID count, when IDs cover `0..count`.
    fn dense_node_count(&self) -> Option<usize> {
        None
    }

    /// Graph whose topology and internal IDs exactly match this store, when one exists.
    /// Return `None` unless all outgoing edges and IDs match the graph.
    fn graph(&self) -> Option<&Graph> {
        None
    }

    /// Outgoing topology for `src`.
    fn outgoing(&self, _src: NodeIndex) -> Result<&[OutgoingEdge], crate::GraphError> {
        Err(crate::GraphError::message(
            "this store does not provide adjacency",
        ))
    }

    /// Borrow edge and destination columns in the same order as `outgoing`.
    /// The slices must have equal lengths. Return `None` to use `outgoing`.
    fn outgoing_columns(&self, _src: NodeIndex) -> Option<(&[EdgeIndex], &[NodeIndex])> {
        None
    }

    /// Optional hook for stores that can batch-load outgoing topology.
    fn prefetch_outgoing(&self, _nodes: &[NodeIndex]) -> Result<(), crate::GraphError> {
        Ok(())
    }

    /// Opt in when prefetching outgoing nodes can reduce storage reads.
    fn prefetches_outgoing(&self) -> bool {
        false
    }

    /// Preload payloads for the outgoing frontier of a graph.
    fn prefetch_payloads(
        &self,
        _graph: &Graph,
        _sources: &[NodeIndex],
    ) -> Result<(), crate::GraphError> {
        Ok(())
    }

    /// Add store-specific counters to a search's statistics.
    fn update_stats(&self, _stats: &mut SearchStats) {}

    /// Native node payload for `id`.
    fn node(&self, id: NodeIndex) -> Result<&Self::Node, crate::GraphError>;

    /// Native edge payload for `id`.
    fn edge(&self, id: EdgeIndex) -> Result<&Self::Edge, crate::GraphError>;
}

/// Conservative bounds for a starting node or a candidate transition.
pub enum TargetCtx<'a, N, E, S> {
    Start {
        start: StartCtx<'a, N, E>,
        state: Option<&'a S>,
    },
    Edge {
        edge: EdgeCtx<'a, 'a, N, E, ()>,
        parent: Option<&'a S>,
        child: Option<&'a S>,
    },
}

/// One outgoing topology entry from a source node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutgoingEdge {
    /// Internal edge row ID.
    pub edge: EdgeIndex,
    /// Internal destination node row ID.
    pub dest: NodeIndex,
}

/// Context passed to [`Kernel::initial_state`].
pub struct StartCtx<'a, N, E> {
    store: StoreRef<'a, N, E>,
    node: NodeIndex,
}

impl<'a, N, E> StartCtx<'a, N, E> {
    fn new(store: StoreRef<'a, N, E>, node: NodeIndex) -> Self {
        Self { store, node }
    }

    /// Internal node row ID.
    pub fn index(&self) -> NodeIndex {
        self.node
    }

    /// The backing graph, when this store has one.
    pub fn graph(&self) -> Option<&'a Graph> {
        self.store.graph()
    }

    /// Read any node payload by graph ID or index. Lazy stores load it on demand.
    pub fn node_at<'id>(&self, node: impl Into<NodeRef<'id>>) -> Result<&'a N, crate::GraphError> {
        let node = node.into();
        let index = match node.as_ref() {
            NodeRef::Index(index) => Some(index),
            NodeRef::Id(id) => self.store.node_index(id)?,
        }
        .ok_or_else(|| crate::GraphError::message(format!("unknown node {node}")))?;
        self.store.node(index)
    }

    /// Read any edge payload by graph ID or index. Lazy stores load it on demand.
    pub fn edge_at<'id>(&self, edge: impl Into<EdgeRef<'id>>) -> Result<&'a E, crate::GraphError> {
        let edge = edge.into();
        let index = match edge.as_ref() {
            EdgeRef::Index(index) => Some(index),
            EdgeRef::Id(id) => self.store.edge_index(id)?,
        }
        .ok_or_else(|| crate::GraphError::message(format!("unknown edge {edge}")))?;
        self.store.edge(index)
    }

    /// External ID for a node, when the store exposes one.
    pub fn node_id_at<'id>(
        &self,
        node: impl Into<NodeRef<'id>>,
    ) -> Result<Option<GraphId<'a>>, crate::GraphError> {
        match self.node_index(node)? {
            Some(index) => self.store.external_node(index),
            None => Ok(None),
        }
    }

    /// External node ID, if available.
    pub fn id(&self) -> Result<Option<GraphId<'a>>, crate::GraphError> {
        self.store.external_node(self.node)
    }

    /// Resolve a graph ID or graph-local node index against this store.
    pub fn node_index<'id>(
        &self,
        node: impl Into<NodeRef<'id>>,
    ) -> Result<Option<NodeIndex>, crate::GraphError> {
        match node.into() {
            NodeRef::Id(id) => self.store.node_index(id),
            NodeRef::Index(index) => Ok(self
                .store
                .dense_node_count()
                .is_none_or(|count| usize::from(index) < count)
                .then_some(index)),
        }
    }

    /// Native node payload.
    pub fn node(&self) -> Result<&'a N, crate::GraphError> {
        self.store.node(self.node)
    }

    /// Test reachability using an index built for this store's graph.
    pub fn reaches<'id>(
        &self,
        index: &crate::ReachIndex,
        group: u32,
        node: impl Into<NodeRef<'id>>,
    ) -> Result<bool, crate::GraphError> {
        let graph = self
            .store
            .graph()
            .context("reachability index requires a graph-backed store")?;
        index.reaches(graph, group, node)
    }

    /// Borrow the ending nodes of a group from an index for this graph.
    pub fn targets<'i>(
        &self,
        index: &'i crate::ReachIndex,
        group: u32,
    ) -> Result<&'i [NodeIndex], crate::GraphError> {
        let graph = self
            .store
            .graph()
            .context("reachability index requires a graph-backed store")?;
        index.targets(graph, group)
    }
}

/// Per-edge context passed to a native [`Kernel`].
pub struct EdgeCtx<'store, 'state, N, E, S> {
    store: StoreRef<'store, N, E>,
    src: NodeIndex,
    dest: NodeIndex,
    edge: EdgeIndex,
    depth: usize,
    state: &'state S,
}

impl<'store, 'state, N, E, S> EdgeCtx<'store, 'state, N, E, S> {
    fn new(store: StoreRef<'store, N, E>, candidate: Candidate, state: &'state S) -> Self {
        Self {
            store,
            src: candidate.src,
            dest: candidate.dest,
            edge: candidate.edge,
            depth: candidate.depth,
            state,
        }
    }

    /// Internal source node row ID.
    pub fn src_index(&self) -> NodeIndex {
        self.src
    }

    /// Internal destination node row ID.
    pub fn dest_index(&self) -> NodeIndex {
        self.dest
    }

    /// Internal edge row ID.
    pub fn edge_index(&self) -> EdgeIndex {
        self.edge
    }

    /// The backing graph, when this store has one.
    pub fn graph(&self) -> Option<&'store Graph> {
        self.store.graph()
    }

    /// Read any node payload by graph ID or index. Lazy stores load it on demand.
    pub fn node_at<'id>(
        &self,
        node: impl Into<NodeRef<'id>>,
    ) -> Result<&'store N, crate::GraphError> {
        let node = node.into();
        let index = match node.as_ref() {
            NodeRef::Index(index) => Some(index),
            NodeRef::Id(id) => self.store.node_index(id)?,
        }
        .ok_or_else(|| crate::GraphError::message(format!("unknown node {node}")))?;
        self.store.node(index)
    }

    /// Read any edge payload by graph ID or index. Lazy stores load it on demand.
    pub fn edge_at<'id>(
        &self,
        edge: impl Into<EdgeRef<'id>>,
    ) -> Result<&'store E, crate::GraphError> {
        let edge = edge.into();
        let index = match edge.as_ref() {
            EdgeRef::Index(index) => Some(index),
            EdgeRef::Id(id) => self.store.edge_index(id)?,
        }
        .ok_or_else(|| crate::GraphError::message(format!("unknown edge {edge}")))?;
        self.store.edge(index)
    }

    /// External ID for a node, when the store exposes one.
    pub fn node_id_at<'id>(
        &self,
        node: impl Into<NodeRef<'id>>,
    ) -> Result<Option<GraphId<'store>>, crate::GraphError> {
        match self.node_index(node)? {
            Some(index) => self.store.external_node(index),
            None => Ok(None),
        }
    }

    /// External source node ID, if available.
    pub fn src_id(&self) -> Result<Option<GraphId<'store>>, crate::GraphError> {
        self.store.external_node(self.src)
    }

    /// Resolve a graph ID or graph-local node index against this store.
    pub fn node_index<'id>(
        &self,
        node: impl Into<NodeRef<'id>>,
    ) -> Result<Option<NodeIndex>, crate::GraphError> {
        match node.into() {
            NodeRef::Id(id) => self.store.node_index(id),
            NodeRef::Index(index) => Ok(self
                .store
                .dense_node_count()
                .is_none_or(|count| usize::from(index) < count)
                .then_some(index)),
        }
    }

    /// External destination node ID, if available.
    pub fn dest_id(&self) -> Result<Option<GraphId<'store>>, crate::GraphError> {
        self.store.external_node(self.dest)
    }

    /// External edge ID, if available.
    pub fn edge_id(&self) -> Result<Option<GraphId<'store>>, crate::GraphError> {
        self.store.external_edge(self.edge)
    }

    /// Native source node payload.
    pub fn src(&self) -> Result<&'store N, crate::GraphError> {
        self.store.node(self.src)
    }

    /// Native destination node payload.
    pub fn dest(&self) -> Result<&'store N, crate::GraphError> {
        self.store.node(self.dest)
    }

    /// Native edge payload.
    pub fn edge(&self) -> Result<&'store E, crate::GraphError> {
        self.store.edge(self.edge)
    }

    /// Depth of the destination in this candidate path; the start is depth zero.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Per-path parent or child state, depending on the callback.
    pub fn state(&self) -> &S {
        self.state
    }

    /// Test reachability using an index built for this store's graph.
    pub fn reaches<'id>(
        &self,
        index: &crate::ReachIndex,
        group: u32,
        node: impl Into<NodeRef<'id>>,
    ) -> Result<bool, crate::GraphError> {
        let graph = self
            .store
            .graph()
            .context("reachability index requires a graph-backed store")?;
        index.reaches(graph, group, node)
    }

    /// Borrow the ending nodes of a group from an index for this graph.
    pub fn targets<'i>(
        &self,
        index: &'i crate::ReachIndex,
        group: u32,
    ) -> Result<&'i [NodeIndex], crate::GraphError> {
        let graph = self
            .store
            .graph()
            .context("reachability index requires a graph-backed store")?;
        index.targets(graph, group)
    }
}

/// Native Rust traversal predicate/state machine.
pub trait Kernel {
    /// Native node payload type.
    type Node;
    /// Native edge payload type.
    type Edge;
    /// Path-local traversal state.
    type State: Clone;
    /// The error returned by the kernel. Use [`std::convert::Infallible`] if
    /// these callbacks cannot fail.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Initial state for a path that begins at `cx.index()`.
    fn initial_state(
        &self,
        cx: &StartCtx<'_, Self::Node, Self::Edge>,
    ) -> Result<Self::State, Self::Error>;

    /// Evaluates edge acceptance, child state, and completion in one call.
    fn transition(
        &self,
        cx: &EdgeCtx<'_, '_, Self::Node, Self::Edge, Self::State>,
    ) -> Result<Transition<Self::State>, Self::Error>;

    /// Return a conservative set of all nodes where this path or a continuation
    /// may yield or complete, or `None` if unknown.
    fn possible_targets<'a>(
        &'a self,
        _cx: &TargetCtx<'a, Self::Node, Self::Edge, Self::State>,
    ) -> Result<Option<Cow<'a, [NodeIndex]>>, Self::Error> {
        Ok(None)
    }

    /// Whether a bound may become more restrictive after evaluating a transition.
    fn targets_depend_on_child_state(&self) -> bool {
        true
    }
}

/// One node in a returned native path.
#[derive(Debug, Clone, PartialEq)]
pub struct PathNode<'a, N, S> {
    /// Internal node row ID.
    pub index: NodeIndex,
    /// Node ID, if available.
    pub id: Option<GraphId<'a>>,
    /// Native node payload.
    pub payload: &'a N,
    /// Optional path-local state at this node.
    pub state: Option<S>,
}

/// One edge in a returned native path.
#[derive(Debug, Clone, PartialEq)]
pub struct PathEdge<'a, E> {
    /// Internal edge row ID.
    pub index: EdgeIndex,
    /// Edge ID, if available.
    pub id: Option<GraphId<'a>>,
    /// Native edge payload.
    pub payload: &'a E,
}

/// One returned native path.
#[derive(Debug, Clone, PartialEq)]
pub struct Path<'a, N, E, S> {
    /// Nodes in path order, including the start and final node.
    pub nodes: Vec<PathNode<'a, N, S>>,
    /// Edges in path order.
    pub edges: Vec<PathEdge<'a, E>>,
    /// Final path-local state.
    pub state: S,
}

/// Native traversal result.
#[derive(Debug)]
pub struct SearchResult<'a, N, E, S> {
    /// Materialized yielded or completed paths.
    pub paths: Vec<Path<'a, N, E, S>>,
    /// Counters for completed work.
    pub stats: SearchStats,
}

/// Deterministic first native path plus traversal counters.
#[derive(Debug)]
pub struct FirstResult<'a, N, E, S> {
    pub path: Option<Path<'a, N, E, S>>,
    pub stats: SearchStats,
}

/// Runs a serial native row-lazy traversal over `store`.
#[allow(clippy::type_complexity)]
pub fn search<'a, K, G>(
    store: &'a G,
    kernel: K,
    run: SearchOptions,
) -> Result<SearchResult<'a, K::Node, K::Edge, K::State>, crate::SearchError<K::Error>>
where
    K: Kernel,
    G: GraphStore<Node = K::Node, Edge = K::Edge>,
{
    search_impl(store, kernel, run).map_err(crate::error::search_error)
}

fn search_impl<'a, K, G>(
    store: &'a G,
    kernel: K,
    run: SearchOptions,
) -> AnyResult<SearchResult<'a, K::Node, K::Edge, K::State>>
where
    K: Kernel,
    G: GraphStore<Node = K::Node, Edge = K::Edge>,
{
    let adapter = NativeSearchAdapter {
        store,
        kernel: &kernel,
        materialize: materialize_native::<G, K::State>,
        materialize_target: materialize_native_target::<G, K::State>,
        materialize_lazy: materialize_native_lazy::<G, K::State>,
    };
    let (run, optimizations) = run.start();
    let result = if let Some(options) = optimizations {
        let reverse = super::targets::build_reverse_for(&adapter, &run, options.reverse)?;
        match options.evaluation {
            super::Evaluation::Incremental => engine::search_serial(
                &super::targets::TargetAdapter {
                    inner: adapter,
                    reverse: reverse.as_ref(),
                    release: options.release_expanded,
                },
                run,
            )?,
            super::Evaluation::Lazy => engine::search_serial(
                &super::lazy::LazyAdapter {
                    inner: adapter,
                    reverse: reverse.as_ref(),
                    retain_history: run.intermediate_states,
                    release_expanded: options.release_expanded,
                },
                run,
            )?,
        }
    } else {
        engine::search_serial(&adapter, run)?
    };
    Ok(SearchResult {
        paths: result.paths,
        stats: result.stats,
    })
}

/// Starts a serial native-store stream without evaluating any edges.
pub fn search_batches<K, G>(
    store: &G,
    kernel: K,
    run: SearchOptions,
    batch_size: usize,
) -> Result<super::NativeSearchStream<'_, K, G>, crate::GraphError>
where
    K: Kernel,
    G: GraphStore<Node = K::Node, Edge = K::Edge>,
{
    super::NativeSearchStream::new(store, kernel, run, batch_size).map_err(Into::into)
}

/// Returns the canonical shallowest native path using stable store edge order.
#[allow(clippy::type_complexity)]
pub fn search_first<'a, K, G>(
    store: &'a G,
    kernel: K,
    run: SearchOptions,
) -> Result<FirstResult<'a, K::Node, K::Edge, K::State>, crate::SearchError<K::Error>>
where
    K: Kernel,
    G: GraphStore<Node = K::Node, Edge = K::Edge>,
{
    let mut result = search(store, kernel, run.first())?;
    Ok(FirstResult {
        path: result.paths.pop(),
        stats: result.stats,
    })
}

type TargetMaterializer<'store, G, S, P> =
    fn(&'store G, &[PathEntry<super::targets::TargetState<S>>], usize, bool) -> AnyResult<P>;
type LazyMaterializer<'store, G, S, P> =
    fn(&'store G, &[PathEntry<super::lazy::LazyState<S>>], usize, bool) -> AnyResult<P>;

pub(crate) struct NativeSearchAdapter<'store, 'kernel, G, K: Kernel, F, P> {
    pub(crate) store: &'store G,
    pub(crate) kernel: &'kernel K,
    pub(crate) materialize: F,
    pub(crate) materialize_target: TargetMaterializer<'store, G, K::State, P>,
    pub(crate) materialize_lazy: LazyMaterializer<'store, G, K::State, P>,
}

impl<'store, 'kernel, G, K, F, P> SearchAdapter for NativeSearchAdapter<'store, 'kernel, G, K, F, P>
where
    K: Kernel,
    G: GraphStore<Node = K::Node, Edge = K::Edge>,
    K::Node: 'store,
    K::Edge: 'store,
    F: Fn(&'store G, &[PathEntry<K::State>], usize, bool) -> AnyResult<P>,
{
    type State = K::State;
    type Path = P;
    type Cache = ();

    fn node_index(&self, external: GraphId<'_>) -> AnyResult<Option<NodeIndex>> {
        self.store.node_index(external).map_err(Into::into)
    }

    fn initial_state(&self, node: NodeIndex) -> AnyResult<Self::State> {
        let store: StoreRef<'store, K::Node, K::Edge> = self.store;
        let cx = StartCtx::new(store, node);
        self.kernel
            .initial_state(&cx)
            .map_err(|e| crate::error::KernelError(e).into())
    }

    fn prefetch_outgoing(&self, nodes: &[NodeIndex]) -> AnyResult<()> {
        self.store.prefetch_outgoing(nodes).map_err(Into::into)
    }

    fn prefetches_outgoing(&self) -> bool {
        self.store.prefetches_outgoing()
    }

    fn dense_node_count(&self) -> Option<usize> {
        self.store.dense_node_count()
    }

    fn out_degree(&self, node: NodeIndex) -> AnyResult<usize> {
        // Graph-backed stores already have the degree in their CSR offsets.
        // Asking for a whole outgoing slice can materialize it just to get its length.
        if let Some(graph) = self.store.graph()
            && (usize::from(node)) < graph.node_count()
        {
            return Ok(graph.repo.out_degree(node));
        }
        Ok(self.store.outgoing(node)?.len())
    }

    fn for_each_range<V>(
        &self,
        node: NodeIndex,
        start: usize,
        end: usize,
        mut visit: V,
    ) -> AnyResult<()>
    where
        V: FnMut(EdgeIndex, NodeIndex) -> AnyResult<bool>,
    {
        if let Some((edges, dests)) = self.store.outgoing_columns(node) {
            for (&edge, &dest) in edges[start..end].iter().zip(&dests[start..end]) {
                if !visit(edge, dest)? {
                    break;
                }
            }
            return Ok(());
        }
        for &OutgoingEdge { edge, dest } in &self.store.outgoing(node)?[start..end] {
            if !visit(edge, dest)? {
                break;
            }
        }
        Ok(())
    }

    fn make_cache(&self) -> Self::Cache {}

    fn eval_edge(
        &self,
        candidate: Candidate,
        state: &Self::State,
        _cache: &Self::Cache,
    ) -> AnyResult<Option<(Self::State, super::engine::Action)>> {
        let store: StoreRef<'store, K::Node, K::Edge> = self.store;
        let cx = EdgeCtx::new(store, candidate, state);
        Ok(
            match self
                .kernel
                .transition(&cx)
                .map_err(crate::error::KernelError)?
            {
                Transition::Reject => None,
                Transition::Continue(state) => Some((state, super::engine::Action::Continue)),
                Transition::Yield(state) => Some((state, super::engine::Action::Yield)),
                Transition::Complete(state) => Some((state, super::engine::Action::Complete)),
            },
        )
    }

    fn materialize(
        &self,
        arena: &[PathEntry<Self::State>],
        path: usize,
        intermediate_states: bool,
    ) -> AnyResult<Self::Path> {
        (self.materialize)(self.store, arena, path, intermediate_states)
    }
}

impl<'store, G, K, F, P> super::targets::TargetBackend
    for NativeSearchAdapter<'store, '_, G, K, F, P>
where
    K: Kernel,
    G: GraphStore<Node = K::Node, Edge = K::Edge>,
    K::Node: 'store,
    K::Edge: 'store,
    F: Fn(&'store G, &[PathEntry<K::State>], usize, bool) -> AnyResult<P>,
{
    fn possible_start(
        &self,
        node: NodeIndex,
        state: Option<&Self::State>,
    ) -> AnyResult<super::targets::TargetBound> {
        let cx = TargetCtx::Start {
            start: StartCtx::new(self.store, node),
            state,
        };
        super::targets::normalize_target(
            self.kernel
                .possible_targets(&cx)
                .map_err(crate::error::KernelError)?,
            self.store.dense_node_count(),
        )
    }
    fn possible_edge(
        &self,
        candidate: Candidate,
        (parent, child): (Option<&Self::State>, Option<&Self::State>),
        _: &Self::Cache,
        current: &super::targets::TargetBound,
    ) -> AnyResult<super::targets::TargetBound> {
        let unit = ();
        let cx = TargetCtx::Edge {
            edge: EdgeCtx::new(self.store, candidate, &unit),
            parent,
            child,
        };
        super::targets::normalize_refinement(
            self.kernel
                .possible_targets(&cx)
                .map_err(crate::error::KernelError)?,
            self.store.dense_node_count(),
            current,
        )
    }
    fn target_needs_post(&self) -> bool {
        self.kernel.targets_depend_on_child_state()
    }
    fn graph(&self) -> Option<&Graph> {
        self.store.graph()
    }
    fn materialize_target(
        &self,
        arena: &[PathEntry<super::targets::TargetState<Self::State>>],
        path: usize,
        history: bool,
    ) -> AnyResult<Self::Path> {
        (self.materialize_target)(self.store, arena, path, history)
    }
    fn materialize_lazy(
        &self,
        arena: &[PathEntry<super::lazy::LazyState<Self::State>>],
        path: usize,
        history: bool,
    ) -> AnyResult<Self::Path> {
        (self.materialize_lazy)(self.store, arena, path, history)
    }
}

pub(crate) fn materialize_native<'store, G: GraphStore, S: Clone>(
    store: &'store G,
    arena: &[PathEntry<S>],
    path: usize,
    intermediate_states: bool,
) -> AnyResult<Path<'store, G::Node, G::Edge, S>> {
    materialize_native_projected(store, arena, path, intermediate_states, |s| s)
}

pub(crate) fn materialize_native_target<'store, G: GraphStore, S: Clone>(
    store: &'store G,
    arena: &[PathEntry<super::targets::TargetState<S>>],
    path: usize,
    intermediate_states: bool,
) -> AnyResult<Path<'store, G::Node, G::Edge, S>> {
    materialize_native_projected(store, arena, path, intermediate_states, |s| {
        s.state.as_ref().expect("requested state retained")
    })
}

pub(crate) fn materialize_native_lazy<'store, G: GraphStore, S: Clone>(
    store: &'store G,
    arena: &[PathEntry<super::lazy::LazyState<S>>],
    path: usize,
    intermediate_states: bool,
) -> AnyResult<Path<'store, G::Node, G::Edge, S>> {
    let completed = arena[path].state();
    let state = completed
        .final_state
        .as_ref()
        .expect("completed path has state")
        .clone();
    let history = intermediate_states.then(|| {
        completed
            .history
            .as_ref()
            .expect("history retained")
            .clone()
    });
    let ids = engine::collect_path(arena, path, |entry| Ok((entry.node, entry.incoming_edge)))?;
    bind_path_payloads(store, ids, state, history)
}

fn materialize_native_projected<'store, G: GraphStore, S: Clone, T>(
    store: &'store G,
    arena: &[PathEntry<T>],
    path: usize,
    intermediate_states: bool,
    project: impl Fn(&T) -> &S,
) -> AnyResult<Path<'store, G::Node, G::Edge, S>> {
    let state = project(arena[path].state()).clone();
    let mut history = intermediate_states.then(|| Vec::with_capacity(arena[path].depth + 1));
    let ids = engine::collect_path(arena, path, |entry| {
        if let Some(history) = &mut history {
            history.push(project(entry.state()).clone());
        }
        Ok((entry.node, entry.incoming_edge))
    })?;
    if let Some(history) = &mut history {
        history.reverse();
    }
    bind_path_payloads(store, ids, state, history)
}

fn bind_path_payloads<G: GraphStore, S>(
    store: &G,
    (nodes, edges): (Vec<NodeIndex>, Vec<EdgeIndex>),
    state: S,
    history: Option<Vec<S>>,
) -> AnyResult<Path<'_, G::Node, G::Edge, S>> {
    let mut history = history.map(Vec::into_iter);
    let nodes = nodes
        .into_iter()
        .map(|id| {
            Ok(PathNode {
                index: id,
                id: store.external_node(id)?,
                payload: store.node(id)?,
                state: history
                    .as_mut()
                    .map(|states| states.next().expect("history matches path")),
            })
        })
        .collect::<AnyResult<Vec<_>>>()?;
    let edges = edges
        .into_iter()
        .map(|id| {
            Ok(PathEdge {
                index: id,
                id: store.external_edge(id)?,
                payload: store.edge(id)?,
            })
        })
        .collect::<AnyResult<Vec<_>>>()?;
    Ok(Path {
        nodes,
        edges,
        state,
    })
}

#[cfg(test)]
mod tests {
    use std::{
        cell::RefCell,
        collections::{BTreeMap, BTreeSet},
        sync::OnceLock,
    };

    use arrow::array::record_batch;
    use pretty_assertions::assert_eq;

    use crate::TraversalStrategy;

    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Account {
        label: &'static str,
        target: bool,
        blocked: bool,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Transfer {
        risk: u64,
        allowed: bool,
    }

    #[derive(Clone, Debug)]
    struct EdgeRow {
        src: NodeIndex,
        dest: NodeIndex,
        payload: Transfer,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RiskState {
        total_risk: u64,
        seen: BTreeSet<NodeIndex>,
        labels: BTreeMap<NodeIndex, &'static str>,
    }

    #[derive(Clone, Debug)]
    struct RiskKernel {
        max_risk: u64,
    }

    impl Kernel for RiskKernel {
        type Node = Account;
        type Edge = Transfer;
        type State = RiskState;
        type Error = crate::GraphError;

        fn initial_state(
            &self,
            cx: &StartCtx<'_, Self::Node, Self::Edge>,
        ) -> Result<Self::State, Self::Error> {
            let mut seen = BTreeSet::new();
            seen.insert(cx.index());
            let mut labels = BTreeMap::new();
            labels.insert(cx.index(), cx.node()?.label);
            Ok(RiskState {
                total_risk: 0,
                seen,
                labels,
            })
        }

        fn transition(
            &self,
            cx: &EdgeCtx<'_, '_, Self::Node, Self::Edge, Self::State>,
        ) -> Result<Transition<Self::State>, Self::Error> {
            let edge = cx.edge()?;
            let dest = cx.dest()?;
            if !(edge.allowed
                && !dest.blocked
                && cx.state().total_risk.saturating_add(edge.risk) <= self.max_risk)
            {
                return Ok(Transition::Reject);
            }
            let mut next = cx.state().clone();
            next.total_risk += edge.risk;
            next.seen.insert(cx.dest_index());
            next.labels.insert(cx.dest_index(), dest.label);
            Ok(if dest.target {
                Transition::Complete(next)
            } else {
                Transition::Continue(next)
            })
        }
    }

    struct CountingStore {
        nodes: Vec<Account>,
        edges: Vec<EdgeRow>,
        outgoing_index: Vec<Vec<EdgeIndex>>,
        node_cache: Vec<OnceLock<Account>>,
        edge_cache: Vec<OnceLock<Transfer>>,
        outgoing_cache: Vec<OnceLock<Vec<OutgoingEdge>>>,
        node_loads: RefCell<BTreeSet<NodeIndex>>,
        edge_loads: RefCell<BTreeSet<EdgeIndex>>,
        outgoing_loads: RefCell<BTreeSet<NodeIndex>>,
    }

    impl CountingStore {
        fn new(nodes: Vec<Account>, edges: Vec<EdgeRow>) -> Self {
            let mut outgoing_index = vec![Vec::new(); nodes.len()];
            for (edge, row) in edges.iter().enumerate() {
                outgoing_index[usize::from(row.src)].push(crate::EdgeIndex(edge as u32));
            }
            let node_cache = (0..nodes.len()).map(|_| OnceLock::new()).collect();
            let edge_cache = (0..edges.len()).map(|_| OnceLock::new()).collect();
            let outgoing_cache = (0..nodes.len()).map(|_| OnceLock::new()).collect();
            Self {
                nodes,
                edges,
                outgoing_index,
                node_cache,
                edge_cache,
                outgoing_cache,
                node_loads: RefCell::new(BTreeSet::new()),
                edge_loads: RefCell::new(BTreeSet::new()),
                outgoing_loads: RefCell::new(BTreeSet::new()),
            }
        }

        fn line() -> Self {
            Self::new(
                vec![
                    Account {
                        label: "start",
                        target: false,
                        blocked: false,
                    },
                    Account {
                        label: "middle",
                        target: false,
                        blocked: false,
                    },
                    Account {
                        label: "target",
                        target: true,
                        blocked: false,
                    },
                    Account {
                        label: "unrelated",
                        target: false,
                        blocked: false,
                    },
                ],
                vec![
                    EdgeRow {
                        src: crate::NodeIndex(0),
                        dest: crate::NodeIndex(1),
                        payload: Transfer {
                            risk: 2,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: crate::NodeIndex(1),
                        dest: crate::NodeIndex(2),
                        payload: Transfer {
                            risk: 3,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: crate::NodeIndex(2),
                        dest: crate::NodeIndex(3),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: crate::NodeIndex(3),
                        dest: crate::NodeIndex(2),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                ],
            )
        }

        fn cycle() -> Self {
            Self::new(
                vec![
                    Account {
                        label: "start",
                        target: false,
                        blocked: false,
                    },
                    Account {
                        label: "middle",
                        target: false,
                        blocked: false,
                    },
                    Account {
                        label: "target",
                        target: true,
                        blocked: false,
                    },
                ],
                vec![
                    EdgeRow {
                        src: crate::NodeIndex(0),
                        dest: crate::NodeIndex(1),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: crate::NodeIndex(1),
                        dest: crate::NodeIndex(0),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: crate::NodeIndex(1),
                        dest: crate::NodeIndex(2),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                ],
            )
        }

        fn loaded_nodes(&self) -> BTreeSet<NodeIndex> {
            self.node_loads.borrow().clone()
        }

        fn loaded_edges(&self) -> BTreeSet<EdgeIndex> {
            self.edge_loads.borrow().clone()
        }

        fn loaded_outgoing(&self) -> BTreeSet<NodeIndex> {
            self.outgoing_loads.borrow().clone()
        }
    }

    impl GraphStore for CountingStore {
        type Node = Account;
        type Edge = Transfer;

        fn dense_node_count(&self) -> Option<usize> {
            Some(self.nodes.len())
        }

        fn outgoing(&self, src: NodeIndex) -> Result<&[OutgoingEdge], crate::GraphError> {
            let src_index = usize::from(src);
            let source = self
                .outgoing_index
                .get(src_index)
                .with_context(|| format!("node row {src} is out of range"))?;
            let cached = self
                .outgoing_cache
                .get(src_index)
                .context("outgoing cache row is missing")?
                .get_or_init(|| {
                    self.outgoing_loads.borrow_mut().insert(src);
                    source
                        .iter()
                        .map(|&edge| OutgoingEdge {
                            edge,
                            dest: self.edges[usize::from(edge)].dest,
                        })
                        .collect()
                });
            Ok(cached)
        }

        fn node(&self, id: NodeIndex) -> Result<&Self::Node, crate::GraphError> {
            let id_index = usize::from(id);
            let source = self
                .nodes
                .get(id_index)
                .with_context(|| format!("node row {id} is out of range"))?;
            Ok(self
                .node_cache
                .get(id_index)
                .context("node cache row is missing")?
                .get_or_init(|| {
                    self.node_loads.borrow_mut().insert(id);
                    source.clone()
                }))
        }

        fn edge(&self, id: EdgeIndex) -> Result<&Self::Edge, crate::GraphError> {
            let id_index = usize::from(id);
            let source = self
                .edges
                .get(id_index)
                .with_context(|| format!("edge row {id} is out of range"))?;
            Ok(self
                .edge_cache
                .get(id_index)
                .context("edge cache row is missing")?
                .get_or_init(|| {
                    self.edge_loads.borrow_mut().insert(id);
                    source.payload.clone()
                }))
        }
    }

    fn run_opts() -> SearchOptions {
        SearchOptions {
            start_nodes: vec![0_u64.into()],
            strategy: TraversalStrategy::BreadthFirst,
            parallel: true,
            ..SearchOptions::default()
        }
    }

    #[test]
    fn native_search_returns_rich_state_without_materializing_unreached_rows() {
        let store = CountingStore::line();
        let result = search(&store, RiskKernel { max_risk: 10 }, run_opts()).unwrap();

        assert_eq!(result.paths.len(), 1);
        let path = &result.paths[0];
        assert_eq!(
            path.nodes.iter().map(|node| node.index).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            path.edges.iter().map(|edge| edge.index).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(path.state.total_risk, 5);
        assert_eq!(
            path.state.seen,
            BTreeSet::from([NodeIndex(0), NodeIndex(1), NodeIndex(2)])
        );
        assert_eq!(
            path.state.labels,
            BTreeMap::from([
                (NodeIndex(0), "start"),
                (NodeIndex(1), "middle"),
                (NodeIndex(2), "target")
            ])
        );
        assert!(path.nodes.iter().all(|node| node.state.is_none()));
        assert!(path.nodes.iter().all(|node| node.id.is_none()));
        assert!(path.edges.iter().all(|edge| edge.id.is_none()));

        assert_eq!(
            store.loaded_nodes(),
            BTreeSet::from([NodeIndex(0), NodeIndex(1), NodeIndex(2)])
        );
        assert_eq!(
            store.loaded_edges(),
            BTreeSet::from([EdgeIndex(0), EdgeIndex(1)])
        );
        assert_eq!(
            store.loaded_outgoing(),
            BTreeSet::from([NodeIndex(0), NodeIndex(1)])
        );
        assert_eq!(result.stats.stopped_paths, 1);
    }

    #[test]
    fn default_start_resolution_checks_dense_bounds_and_id_width() {
        let store = CountingStore::line();
        assert_eq!(
            store.node_index(GraphId::U64(1)).unwrap(),
            Some(NodeIndex(1))
        );
        for id in [
            GraphId::Str("middle".into()),
            GraphId::U64(store.nodes.len() as u64),
            GraphId::U64(u64::from(NodeIndex::MAX) + 1),
        ] {
            assert_eq!(store.node_index(id).unwrap(), None);
        }
    }

    #[test]
    fn native_intermediate_states_are_attached_to_path_nodes() {
        let store = CountingStore::line();
        let result = search(
            &store,
            RiskKernel { max_risk: 10 },
            SearchOptions {
                intermediate_states: true,
                ..run_opts()
            },
        )
        .unwrap();

        let path = &result.paths[0];
        assert_eq!(
            path.nodes
                .iter()
                .map(|node| node.state.as_ref().unwrap().total_risk)
                .collect::<Vec<_>>(),
            vec![0, 2, 5]
        );
        assert_eq!(path.nodes.last().unwrap().state.as_ref(), Some(&path.state));
    }

    #[test]
    fn native_search_preserves_revisit_rules_before_payload_loads() {
        let store = CountingStore::cycle();
        let result = search(&store, RiskKernel { max_risk: 10 }, run_opts()).unwrap();

        assert_eq!(
            result.paths[0]
                .nodes
                .iter()
                .map(|node| node.index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(result.stats.skipped_revisits, 1);
        assert_eq!(
            store.loaded_edges(),
            BTreeSet::from([EdgeIndex(0), EdgeIndex(2)])
        );
    }

    #[test]
    fn eager_graph_store_adapts_existing_graph_topology() {
        let graph = Graph::from_arrow(
            record_batch!(
                ("id", Utf8, ["a", "b", "c"]),
                ("kind", Utf8, ["start", "middle", "target"])
            )
            .unwrap(),
            record_batch!(
                ("id", Utf8, ["ab", "bc"]),
                ("src", Utf8, ["a", "b"]),
                ("dest", Utf8, ["b", "c"])
            )
            .unwrap(),
        )
        .unwrap();
        let nodes = vec![
            Account {
                label: "start",
                target: false,
                blocked: false,
            },
            Account {
                label: "middle",
                target: false,
                blocked: false,
            },
            Account {
                label: "target",
                target: true,
                blocked: false,
            },
        ];
        let edges = vec![
            Transfer {
                risk: 2,
                allowed: true,
            },
            Transfer {
                risk: 3,
                allowed: true,
            },
        ];
        let store = graph
            .with_store((nodes.as_slice(), edges.as_slice()))
            .unwrap();

        let result = search(
            &store,
            RiskKernel { max_risk: 10 },
            SearchOptions {
                start_nodes: vec!["a".into()],
                strategy: TraversalStrategy::BreadthFirst,
                ..SearchOptions::default()
            },
        )
        .unwrap();

        assert!(store.data.outgoing.get().is_none());
        assert_eq!(
            store.outgoing(crate::NodeIndex(0)).unwrap(),
            [OutgoingEdge {
                edge: crate::EdgeIndex(0),
                dest: crate::NodeIndex(1)
            }]
        );
        assert_eq!(
            result.paths[0]
                .nodes
                .iter()
                .map(|node| node.id.clone())
                .collect::<Vec<_>>(),
            vec![
                Some(GraphId::Str("a".into())),
                Some(GraphId::Str("b".into())),
                Some(GraphId::Str("c".into()))
            ]
        );
        assert_eq!(
            result.paths[0]
                .edges
                .iter()
                .map(|edge| edge.id.clone())
                .collect::<Vec<_>>(),
            vec![
                Some(GraphId::Str("ab".into())),
                Some(GraphId::Str("bc".into()))
            ]
        );
    }
}
