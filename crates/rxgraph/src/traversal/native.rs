//! Typed payloads and kernels for graph traversal.
//!
//! A custom [`GraphStore`] can provide adjacency as well as payloads.

use std::result::Result;
mod columns;
mod implicit;
mod payload;

pub use columns::{
    ArrowColumn, ArrowColumns, ArrowString, ArrowValue, Column, ColumnPayloads, ColumnRef,
    ColumnRow, ColumnRows, ColumnStore, NativeColumn, NativeColumns,
};

pub use super::stream::{NativeSearchStream, TypedSearchStream};
pub use implicit::ImplicitGraph;
pub use payload::{InMemoryPayloads, Native};
use std::borrow::Cow;

use anyhow::{Context, Result as AnyResult};

use crate::{
    graph::{Edge, EdgeId, EdgeIndex, Graph, Neighbor, Node, NodeId, NodeIndex},
    traversal::{
        SearchOptions, SearchStats, Transition,
        engine::{self, Candidate, SearchAdapter},
    },
};

type StoreRef<'a, N, E> = &'a dyn GraphStore<Node = N, Edge = E>;

impl Graph {
    /// Iterate over node IDs and payloads in input order.
    pub fn nodes(&self) -> impl ExactSizeIterator<Item = Node<super::ArrowRow<'_>>> + '_ {
        (0..self.node_count()).map(|id| Node {
            id: NodeId(id),
            payload: super::ArrowRow::new(self.node_payloads(), id),
        })
    }

    /// Iterate over edge IDs, endpoints and payloads, grouped by source node.
    pub fn edges(&self) -> impl Iterator<Item = Edge<super::ArrowRow<'_>>> + '_ {
        (0..self.node_count()).flat_map(move |src| {
            self.repo
                .outgoing(NodeIndex(src as u32))
                .map(move |(edge, dest)| Edge {
                    id: edge.into(),
                    source: NodeId(src),
                    destination: dest.into(),
                    payload: super::ArrowRow::new(self.edge_payloads(), usize::from(edge)),
                })
        })
    }

    /// Iterate over outgoing edges and their destination payloads.
    /// An unknown node ID returns an error.
    pub fn outgoing(
        &self,
        source: impl Into<NodeId>,
    ) -> Result<
        impl Iterator<Item = Neighbor<super::ArrowRow<'_>, super::ArrowRow<'_>>> + '_,
        crate::GraphError,
    > {
        let source = source.into();
        let index = self.required_internal_node(source)?;
        Ok(self.repo.outgoing(index).map(move |(edge, dest)| Neighbor {
            node: Node {
                id: dest.into(),
                payload: super::ArrowRow::new(self.node_payloads(), usize::from(dest)),
            },
            edge: Edge {
                id: edge.into(),
                source,
                destination: dest.into(),
                payload: super::ArrowRow::new(self.edge_payloads(), usize::from(edge)),
            },
        }))
    }

    /// Iterate over incoming edges and their source payloads.
    /// The reverse adjacency index is built on first use.
    pub fn incoming(
        &self,
        destination: impl Into<NodeId>,
    ) -> Result<
        impl Iterator<Item = Neighbor<super::ArrowRow<'_>, super::ArrowRow<'_>>> + '_,
        crate::GraphError,
    > {
        let destination = destination.into();
        let index = self.required_internal_node(destination)?;
        Ok(self
            .repo
            .incoming_edges(index)
            .map(move |(edge, source)| Neighbor {
                node: Node {
                    id: source.into(),
                    payload: super::ArrowRow::new(self.node_payloads(), usize::from(source)),
                },
                edge: Edge {
                    id: edge.into(),
                    source: source.into(),
                    destination,
                    payload: super::ArrowRow::new(self.edge_payloads(), usize::from(edge)),
                },
            }))
    }

    /// Read an in-memory node payload by graph-local ID.
    pub fn node_at(
        &self,
        node: impl Into<NodeId>,
    ) -> Result<super::ArrowRow<'_>, crate::GraphError> {
        let node = node.into();
        let index = self
            .resolve_node(node)
            .ok_or_else(|| crate::GraphError::message(format!("unknown node {node}")))?;
        Ok(super::ArrowRow::new(
            self.node_payloads(),
            usize::from(index),
        ))
    }

    /// Find the first matching node in breadth-first order, including `start`.
    #[cfg(feature = "algorithms")]
    pub fn bfs_find(
        &self,
        start: impl Into<NodeId>,
        max_depth: Option<usize>,
        mut matches: impl FnMut(super::ArrowRow<'_>) -> bool,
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
        mut matches: impl FnMut(super::ArrowRow<'_>) -> bool,
    ) -> Result<Option<NodeId>, crate::GraphError> {
        self.find_observe(start.into(), max_depth, true, |id| {
            Ok(matches(self.node_at(id)?))
        })
    }

    /// Read an in-memory edge payload by graph-local ID.
    pub fn edge_at(
        &self,
        edge: impl Into<EdgeId>,
    ) -> Result<super::ArrowRow<'_>, crate::GraphError> {
        let edge = edge.into();
        let index = self
            .resolve_edge(edge)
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

    /// Whether a graph-local node ID exists in this store.
    fn contains_node(&self, id: NodeId) -> Result<bool, crate::GraphError> {
        Ok(self.dense_node_count().is_none_or(|count| id.0 < count))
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
    fn outgoing(&self, _src: NodeId) -> Result<&[OutgoingEdge], crate::GraphError> {
        Err(crate::GraphError::message(
            "this store does not provide adjacency",
        ))
    }

    /// Borrow edge and destination IDs in the same order as `outgoing`.
    /// Both slices must have equal lengths. Return `None` to use `outgoing`.
    fn outgoing_columns(&self, _src: NodeId) -> Option<(&[EdgeId], &[NodeId])> {
        None
    }

    /// Optional hook for stores that can batch-load outgoing topology.
    fn prefetch_outgoing(&self, _nodes: &[NodeId]) -> Result<(), crate::GraphError> {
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
        _sources: &[NodeId],
    ) -> Result<(), crate::GraphError> {
        Ok(())
    }

    /// Add store-specific counters to a search's statistics.
    fn update_stats(&self, _stats: &mut SearchStats) {}

    /// Native node payload for `id`.
    fn node(&self, id: NodeId) -> Result<&Self::Node, crate::GraphError>;

    /// Native edge payload for `id`.
    fn edge(&self, id: EdgeId) -> Result<&Self::Edge, crate::GraphError>;
}

fn resolve_store_node(
    store: &(impl GraphStore + ?Sized),
    id: NodeId,
) -> Result<Option<NodeIndex>, crate::GraphError> {
    let Ok(index) = NodeIndex::try_from(id.0) else {
        return Ok(None);
    };
    if index == NodeIndex::MAX {
        return Ok(None);
    }
    Ok(store.contains_node(id)?.then_some(index))
}

fn resolve_store_edge(store: &(impl GraphStore + ?Sized), id: EdgeId) -> Option<EdgeIndex> {
    EdgeIndex::try_from(id.0).ok().filter(|&index| {
        store
            .graph()
            .is_none_or(|graph| usize::from(index) < graph.edge_count())
    })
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
    pub edge: EdgeId,
    /// Internal destination node row ID.
    pub dest: NodeId,
}

/// Context passed to [`Kernel::initial_state`].
///
/// Bound node fields must come from the node columns for this graph. Column
/// provenance and the node/edge domain are not checked: [`NodeId`] and
/// [`EdgeId`] are aliases of the same type.
pub struct StartCtx<'a, N, E> {
    store: StoreRef<'a, N, E>,
    node: NodeIndex,
}

impl<'a, N, E> StartCtx<'a, N, E> {
    fn new(store: StoreRef<'a, N, E>, node: NodeIndex) -> Self {
        Self { store, node }
    }

    /// Graph-local ID of the starting node.
    pub fn id(&self) -> NodeId {
        self.node.into()
    }

    /// The backing graph, when this store has one.
    pub fn graph(&self) -> Option<&'a Graph> {
        self.store.graph()
    }

    /// Read any node payload by graph-local ID.
    pub fn node_at(&self, node: impl Into<NodeId>) -> Result<&'a N, crate::GraphError> {
        let node = node.into();
        let index = resolve_store_node(self.store, node)?
            .ok_or_else(|| crate::GraphError::message(format!("unknown node {node}")))?;
        self.store.node(index.into())
    }

    /// Read any edge payload by graph-local ID.
    pub fn edge_at(&self, edge: impl Into<EdgeId>) -> Result<&'a E, crate::GraphError> {
        let edge = edge.into();
        let index = resolve_store_edge(self.store, edge)
            .ok_or_else(|| crate::GraphError::message(format!("unknown edge {edge}")))?;
        self.store.edge(index.into())
    }

    /// Read a bound field for the starting node. Bind the column before searching.
    #[inline]
    pub fn node_field<T>(&self, column: &impl Column<T>) -> Result<Option<T>, crate::GraphError> {
        column.get(usize::from(self.node))
    }

    /// Borrow a bound field for the starting node.
    #[inline]
    pub fn node_field_ref<'c, T: ?Sized>(
        &self,
        column: &'c impl ColumnRef<T>,
    ) -> Result<Option<&'c T>, crate::GraphError> {
        column.get_ref(usize::from(self.node))
    }

    /// Native node payload.
    pub fn node(&self) -> Result<&'a N, crate::GraphError> {
        self.store.node(self.node.into())
    }

    /// Test reachability using an index built for this store's graph.
    pub fn reaches(
        &self,
        index: &crate::ReachIndex,
        group: u32,
        node: impl Into<NodeId>,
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
    ) -> Result<&'i [NodeId], crate::GraphError> {
        let graph = self
            .store
            .graph()
            .context("reachability index requires a graph-backed store")?;
        index.targets(graph, group)
    }
}

/// Per-edge context passed to a native [`Kernel`].
///
/// Bound fields must come from this graph's matching node or edge columns.
/// Column provenance and the node/edge domain are not checked: [`NodeId`] and
/// [`EdgeId`] are aliases of the same type.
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

    /// Graph-local source node ID.
    pub fn src_id(&self) -> NodeId {
        self.src.into()
    }

    /// Graph-local destination node ID.
    pub fn dest_id(&self) -> NodeId {
        self.dest.into()
    }

    /// Graph-local edge ID.
    pub fn edge_id(&self) -> EdgeId {
        self.edge.into()
    }

    /// The backing graph, when this store has one.
    pub fn graph(&self) -> Option<&'store Graph> {
        self.store.graph()
    }

    /// Read any node payload by graph-local ID.
    pub fn node_at(&self, node: impl Into<NodeId>) -> Result<&'store N, crate::GraphError> {
        let node = node.into();
        let index = resolve_store_node(self.store, node)?
            .ok_or_else(|| crate::GraphError::message(format!("unknown node {node}")))?;
        self.store.node(index.into())
    }

    /// Read any edge payload by graph-local ID.
    pub fn edge_at(&self, edge: impl Into<EdgeId>) -> Result<&'store E, crate::GraphError> {
        let edge = edge.into();
        let index = resolve_store_edge(self.store, edge)
            .ok_or_else(|| crate::GraphError::message(format!("unknown edge {edge}")))?;
        self.store.edge(index.into())
    }

    /// Read a bound source-node field.
    #[inline]
    pub fn src_field<T>(&self, column: &impl Column<T>) -> Result<Option<T>, crate::GraphError> {
        column.get(usize::from(self.src))
    }

    /// Read a bound destination-node field.
    #[inline]
    pub fn dest_field<T>(&self, column: &impl Column<T>) -> Result<Option<T>, crate::GraphError> {
        column.get(usize::from(self.dest))
    }

    /// Read a bound edge field.
    #[inline]
    pub fn edge_field<T>(&self, column: &impl Column<T>) -> Result<Option<T>, crate::GraphError> {
        column.get(usize::from(self.edge))
    }

    /// Borrow a bound source-node field.
    #[inline]
    pub fn src_field_ref<'c, T: ?Sized>(
        &self,
        column: &'c impl ColumnRef<T>,
    ) -> Result<Option<&'c T>, crate::GraphError> {
        column.get_ref(usize::from(self.src))
    }

    /// Borrow a bound destination-node field.
    #[inline]
    pub fn dest_field_ref<'c, T: ?Sized>(
        &self,
        column: &'c impl ColumnRef<T>,
    ) -> Result<Option<&'c T>, crate::GraphError> {
        column.get_ref(usize::from(self.dest))
    }

    /// Borrow a bound edge field.
    #[inline]
    pub fn edge_field_ref<'c, T: ?Sized>(
        &self,
        column: &'c impl ColumnRef<T>,
    ) -> Result<Option<&'c T>, crate::GraphError> {
        column.get_ref(usize::from(self.edge))
    }

    /// Native source node payload.
    pub fn src(&self) -> Result<&'store N, crate::GraphError> {
        self.store.node(self.src.into())
    }

    /// Native destination node payload.
    pub fn dest(&self) -> Result<&'store N, crate::GraphError> {
        self.store.node(self.dest.into())
    }

    /// Native edge payload.
    pub fn edge(&self) -> Result<&'store E, crate::GraphError> {
        self.store.edge(self.edge.into())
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
    pub fn reaches(
        &self,
        index: &crate::ReachIndex,
        group: u32,
        node: impl Into<NodeId>,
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
    ) -> Result<&'i [NodeId], crate::GraphError> {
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

    /// Initial state for a path that begins at `cx.id()`.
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
    ) -> Result<Option<Cow<'a, [NodeId]>>, Self::Error> {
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
    /// Graph-local node ID.
    pub id: NodeId,
    /// Native node payload.
    pub payload: &'a N,
    /// Optional path-local state at this node.
    pub state: Option<S>,
}

/// One edge in a returned native path.
#[derive(Debug, Clone, PartialEq)]
pub struct PathEdge<'a, E> {
    /// Graph-local edge ID.
    pub id: EdgeId,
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

/// Runs a serial native traversal over `store`.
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
    };
    let (run, optimizations) = run.start();
    let result = if let Some(options) = optimizations {
        let reverse = super::targets::build_reverse_for(&adapter, &run, options.reverse)?;
        engine::search_serial(
            &super::targets::TargetAdapter {
                inner: adapter,
                reverse: reverse.as_ref(),
                release: options.release_expanded,
            },
            run,
        )?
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
    fn(&'store G, &super::engine::PathView<super::targets::TargetState<S>>, bool) -> AnyResult<P>;

pub(crate) struct NativeSearchAdapter<'store, 'kernel, G, K: Kernel, F, P> {
    pub(crate) store: &'store G,
    pub(crate) kernel: &'kernel K,
    pub(crate) materialize: F,
    pub(crate) materialize_target: TargetMaterializer<'store, G, K::State, P>,
}

impl<'store, 'kernel, G, K, F, P> SearchAdapter for NativeSearchAdapter<'store, 'kernel, G, K, F, P>
where
    K: Kernel,
    G: GraphStore<Node = K::Node, Edge = K::Edge>,
    K::Node: 'store,
    K::Edge: 'store,
    F: Fn(&'store G, &super::engine::PathView<K::State>, bool) -> AnyResult<P>,
{
    type State = K::State;
    type Path = P;
    type Cache = ();

    fn prepare(&self, deadline: super::timeout::Deadline) -> AnyResult<()> {
        if let Some(graph) = self.store.graph() {
            graph
                .repo
                .try_prepare_csr(|index| deadline.check_every(index))?;
        }
        Ok(())
    }

    fn node_index(&self, external: NodeId) -> AnyResult<Option<NodeIndex>> {
        resolve_store_node(self.store, external).map_err(Into::into)
    }

    fn initial_state(&self, node: NodeIndex) -> AnyResult<Self::State> {
        let store: StoreRef<'store, K::Node, K::Edge> = self.store;
        let cx = StartCtx::new(store, node);
        self.kernel
            .initial_state(&cx)
            .map_err(|e| crate::error::KernelError(e).into())
    }

    fn prefetch_outgoing(&self, nodes: &[NodeIndex]) -> AnyResult<()> {
        const STACK_CAPACITY: usize = 64;
        if let [node] = nodes {
            return self
                .store
                .prefetch_outgoing(&[(*node).into()])
                .map_err(Into::into);
        }
        if nodes.len() <= STACK_CAPACITY {
            let mut ids = [NodeId(0); STACK_CAPACITY];
            for (id, node) in ids.iter_mut().zip(nodes) {
                *id = (*node).into();
            }
            self.store
                .prefetch_outgoing(&ids[..nodes.len()])
                .map_err(Into::into)
        } else {
            let ids: Vec<_> = nodes.iter().copied().map(NodeId::from).collect();
            self.store.prefetch_outgoing(&ids).map_err(Into::into)
        }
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
        Ok(self.store.outgoing(node.into())?.len())
    }

    #[inline(always)]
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
        if let Some(graph) = self.store.graph() {
            return graph.repo.visit_outgoing_range(node, start, end, visit);
        }
        let mut visit_ids = |edge: EdgeId, dest: NodeId| -> AnyResult<bool> {
            let edge = EdgeIndex::try_from(edge.0)
                .map_err(|_| anyhow::anyhow!("edge ID out of range: {edge}"))?;
            if self
                .store
                .dense_node_count()
                .is_some_and(|count| dest.0 >= count)
            {
                anyhow::bail!("node ID out of range: {dest}");
            }
            let dest = NodeIndex::try_from(dest.0)
                .map_err(|_| anyhow::anyhow!("node ID out of range: {dest}"))?;
            anyhow::ensure!(dest != NodeIndex::MAX, "node ID out of range: {dest}");
            visit(edge, dest)
        };
        if let Some((edges, dests)) = self.store.outgoing_columns(node.into()) {
            anyhow::ensure!(
                edges.len() == dests.len(),
                "outgoing columns must have equal lengths"
            );
            anyhow::ensure!(
                end <= edges.len(),
                "outgoing columns do not match outgoing rows"
            );
            for (&edge, &dest) in edges[start..end].iter().zip(&dests[start..end]) {
                if !visit_ids(edge, dest)? {
                    break;
                }
            }
        } else {
            for &OutgoingEdge { edge, dest } in &self.store.outgoing(node.into())?[start..end] {
                if !visit_ids(edge, dest)? {
                    break;
                }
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
        path: &super::engine::PathView<Self::State>,
        intermediate_states: bool,
    ) -> AnyResult<Self::Path> {
        (self.materialize)(self.store, path, intermediate_states)
    }
}

impl<'store, G, K, F, P> super::targets::TargetBackend
    for NativeSearchAdapter<'store, '_, G, K, F, P>
where
    K: Kernel,
    G: GraphStore<Node = K::Node, Edge = K::Edge>,
    K::Node: 'store,
    K::Edge: 'store,
    F: Fn(&'store G, &super::engine::PathView<K::State>, bool) -> AnyResult<P>,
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
        path: &super::engine::PathView<super::targets::TargetState<Self::State>>,
        history: bool,
    ) -> AnyResult<Self::Path> {
        (self.materialize_target)(self.store, path, history)
    }
}

pub(crate) fn materialize_native<'store, G: GraphStore, S: Clone>(
    store: &'store G,
    path: &super::engine::PathView<S>,
    intermediate_states: bool,
) -> AnyResult<Path<'store, G::Node, G::Edge, S>> {
    materialize_native_projected(store, path, intermediate_states, |s| s)
}

pub(crate) fn materialize_native_target<'store, G: GraphStore, S: Clone>(
    store: &'store G,
    path: &super::engine::PathView<super::targets::TargetState<S>>,
    intermediate_states: bool,
) -> AnyResult<Path<'store, G::Node, G::Edge, S>> {
    materialize_native_projected(store, path, intermediate_states, |s| {
        s.state.as_ref().expect("requested state retained")
    })
}

fn materialize_native_projected<'store, G: GraphStore, S: Clone, T>(
    store: &'store G,
    path: &super::engine::PathView<T>,
    intermediate_states: bool,
    project: impl Fn(&T) -> &S,
) -> AnyResult<Path<'store, G::Node, G::Edge, S>> {
    let state = project(path.state()).clone();
    if !intermediate_states {
        if let super::engine::PathView::Bfs {
            steps, leaf, depth, ..
        } = path
        {
            return with_bfs_entries(steps, leaf, *depth, |entries| {
                bind_path_payloads(
                    store,
                    entries,
                    state,
                    None,
                    |e| e.node,
                    |e| (e.parent != u32::MAX).then_some(e.edge),
                )
            });
        }
    }
    with_path_entries(path, |entries| {
        let mut history = intermediate_states.then(|| Vec::with_capacity(path.depth() + 1));
        if let Some(history) = &mut history {
            for entry in entries.iter() {
                history.push(project(entry.state()).clone());
            }
            history.reverse();
        }
        bind_path_payloads(
            store,
            entries,
            state,
            history,
            |e| e.node,
            |e| e.incoming_edge,
        )
    })
}

fn with_bfs_entries<'a, R>(
    steps: &'a [super::engine::BfsStep],
    leaf: &'a super::engine::BfsStep,
    depth: usize,
    bind: impl FnOnce(&[&'a super::engine::BfsStep]) -> R,
) -> R {
    let mut short = [leaf; 16];
    let mut long;
    let entries = if depth < short.len() {
        &mut short[..=depth]
    } else {
        long = vec![leaf; depth + 1];
        &mut long[..]
    };
    let mut step = leaf;
    for slot in entries.iter_mut() {
        *slot = step;
        if step.parent != u32::MAX {
            step = &steps[step.parent as usize];
        }
    }
    bind(entries)
}

fn with_path_entries<'a, T, R>(
    path: &super::engine::PathView<'a, T>,
    bind: impl FnOnce(&[super::engine::PathNodeView<'a, T>]) -> R,
) -> R {
    let mut iter = path.entries();
    let first = iter.next().expect("path has a leaf");
    let mut short = [first; 16];
    let mut long;
    let entries = if path.depth() < short.len() {
        &mut short[..=path.depth()]
    } else {
        long = vec![first; path.depth() + 1];
        &mut long[..]
    };
    for (slot, entry) in entries.iter_mut().skip(1).zip(iter) {
        *slot = entry;
    }
    bind(entries)
}

fn bind_path_payloads<'store, G: GraphStore, S, T>(
    store: &'store G,
    entries: &[T],
    state: S,
    history: Option<Vec<S>>,
    node: impl Fn(&T) -> NodeIndex,
    edge: impl Fn(&T) -> Option<EdgeIndex>,
) -> AnyResult<Path<'store, G::Node, G::Edge, S>> {
    let mut history = history.map(Vec::into_iter);
    let mut nodes = Vec::with_capacity(entries.len());
    for entry in entries.iter().rev() {
        let id = node(entry);
        nodes.push(PathNode {
            id: id.into(),
            payload: store.node(id.into())?,
            state: history
                .as_mut()
                .map(|states| states.next().expect("history matches path")),
        });
    }
    let mut edges = Vec::with_capacity(entries.len().saturating_sub(1));
    for id in entries.iter().rev().filter_map(edge) {
        edges.push(PathEdge {
            id: id.into(),
            payload: store.edge(id.into())?,
        });
    }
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

    #[derive(Debug)]
    struct TracedState {
        value: u32,
        events: std::rc::Rc<RefCell<Vec<String>>>,
    }

    impl Clone for TracedState {
        fn clone(&self) -> Self {
            self.events
                .borrow_mut()
                .push(format!("clone {}", self.value));
            Self {
                value: self.value,
                events: self.events.clone(),
            }
        }
    }

    struct TracedStore {
        events: std::rc::Rc<RefCell<Vec<String>>>,
        fail: Option<String>,
        nodes: [u32; 3],
        edges: [u32; 2],
    }

    impl TracedStore {
        fn record(&self, event: String) -> Result<(), crate::GraphError> {
            self.events.borrow_mut().push(event.clone());
            if self.fail.as_deref() == Some(&event) {
                return Err(crate::GraphError::message(event));
            }
            Ok(())
        }
    }

    impl GraphStore for TracedStore {
        type Node = u32;
        type Edge = u32;
        fn node(&self, id: NodeId) -> Result<&u32, crate::GraphError> {
            self.record(format!("node {}", id.0))?;
            Ok(&self.nodes[id.0])
        }
        fn edge(&self, id: EdgeId) -> Result<&u32, crate::GraphError> {
            self.record(format!("edge {}", id.0))?;
            Ok(&self.edges[id.0])
        }
    }

    enum TestPath<S> {
        Bfs {
            steps: Vec<engine::BfsStep>,
            states: Vec<Option<S>>,
        },
        Dfs {
            steps: Vec<engine::DfsStep>,
            states: Vec<S>,
        },
    }

    impl<S> TestPath<S> {
        fn new(states: Vec<S>, bfs: bool) -> Self {
            if bfs {
                let steps = (0..states.len())
                    .map(|i| engine::BfsStep {
                        node: NodeIndex(i as u32),
                        edge: EdgeIndex((i as u32).saturating_sub(1)),
                        parent: if i == 0 { u32::MAX } else { (i - 1) as u32 },
                    })
                    .collect();
                Self::Bfs {
                    steps,
                    states: states.into_iter().map(Some).collect(),
                }
            } else {
                let steps = (0..states.len())
                    .map(|i| engine::DfsStep {
                        node: NodeIndex(i as u32),
                        incoming_edge: (i > 0).then(|| EdgeIndex((i - 1) as u32)),
                    })
                    .collect();
                Self::Dfs { steps, states }
            }
        }

        fn view(&self) -> engine::PathView<'_, S> {
            match self {
                Self::Bfs { steps, states } => engine::PathView::Bfs {
                    steps,
                    states,
                    leaf: steps.last().unwrap(),
                    leaf_state: states.last().unwrap().as_ref().unwrap(),
                    depth: steps.len() - 1,
                },
                Self::Dfs { steps, states } => engine::PathView::Dfs {
                    steps,
                    states,
                    terminal: None,
                },
            }
        }
    }

    #[test]
    fn native_materialization_preserves_clone_read_and_failure_order() {
        for bfs in [false, true] {
            let events = std::rc::Rc::new(RefCell::new(Vec::new()));
            let state = |value| TracedState {
                value,
                events: events.clone(),
            };
            let arena = TestPath::new(vec![state(0), state(1), state(2)], bfs);
            let mut store = TracedStore {
                events: events.clone(),
                fail: None,
                nodes: [10, 11, 12],
                edges: [20, 21],
            };
            let path = materialize_native(&store, &arena.view(), true).unwrap();
            assert_eq!(
                path.nodes
                    .iter()
                    .map(|n| (n.id.0, *n.payload, n.state.as_ref().unwrap().value))
                    .collect::<Vec<_>>(),
                vec![(0, 10, 0), (1, 11, 1), (2, 12, 2)]
            );
            assert_eq!(
                path.edges
                    .iter()
                    .map(|e| (e.id.0, *e.payload))
                    .collect::<Vec<_>>(),
                vec![(0, 20), (1, 21)]
            );
            assert_eq!(path.state.value, 2);
            let expected = [
                "clone 2", "clone 2", "clone 1", "clone 0", "node 0", "node 1", "node 2", "edge 0",
                "edge 1",
            ];
            assert_eq!(*events.borrow(), expected);
            for failure in ["node 1", "edge 0", "edge 1"] {
                events.borrow_mut().clear();
                store.fail = Some(failure.to_string());
                assert_eq!(
                    materialize_native(&store, &arena.view(), true)
                        .unwrap_err()
                        .to_string(),
                    failure
                );
                let end = expected.iter().position(|event| *event == failure).unwrap();
                assert_eq!(*events.borrow(), expected[..=end]);
            }
            store.fail = None;
            events.borrow_mut().clear();
            let path = materialize_native(&store, &arena.view(), false).unwrap();
            assert!(path.nodes.iter().all(|n| n.state.is_none()));
            assert_eq!(
                *events.borrow(),
                ["clone 2", "node 0", "node 1", "node 2", "edge 0", "edge 1"]
            );
        }
    }

    #[test]
    fn native_target_materialization_preserves_history_and_read_order() {
        for bfs in [false, true] {
            let events = std::rc::Rc::new(RefCell::new(Vec::new()));
            let target = |value| super::super::targets::TargetState {
                state: Some(TracedState {
                    value,
                    events: events.clone(),
                }),
                targets: None,
            };
            let arena = TestPath::new(vec![target(0), target(1), target(2)], bfs);
            let store = TracedStore {
                events: events.clone(),
                fail: None,
                nodes: [10, 11, 12],
                edges: [20, 21],
            };
            let path = materialize_native_target(&store, &arena.view(), true).unwrap();
            assert_eq!(
                path.nodes
                    .iter()
                    .map(|n| n.state.as_ref().unwrap().value)
                    .collect::<Vec<_>>(),
                vec![0, 1, 2]
            );
            assert_eq!(
                *events.borrow(),
                [
                    "clone 2", "clone 2", "clone 1", "clone 0", "node 0", "node 1", "node 2",
                    "edge 0", "edge 1"
                ]
            );
        }
    }

    #[test]
    fn native_materialization_handles_long_paths() {
        for bfs in [false, true] {
            struct Store(Vec<usize>);
            impl GraphStore for Store {
                type Node = usize;
                type Edge = usize;
                fn node(&self, id: NodeId) -> Result<&usize, crate::GraphError> {
                    Ok(&self.0[id.0])
                }
                fn edge(&self, id: EdgeId) -> Result<&usize, crate::GraphError> {
                    Ok(&self.0[id.0])
                }
            }
            for depth in [0, 15, 16, 1024] {
                let store = Store((0..=depth).collect());
                let arena = TestPath::new((0..=depth).collect(), bfs);
                let path = materialize_native(&store, &arena.view(), true).unwrap();
                assert_eq!(path.nodes.len(), depth + 1);
                assert_eq!(path.edges.len(), depth);
                for (i, node) in path.nodes.iter().enumerate() {
                    assert_eq!((node.id.0, *node.payload, node.state), (i, i, Some(i)));
                }
                for (i, edge) in path.edges.iter().enumerate() {
                    assert_eq!((edge.id.0, *edge.payload), (i, i));
                }
            }
        }
    }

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
        src: NodeId,
        dest: NodeId,
        payload: Transfer,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RiskState {
        total_risk: u64,
        seen: BTreeSet<NodeId>,
        labels: BTreeMap<NodeId, &'static str>,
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
            seen.insert(cx.id());
            let mut labels = BTreeMap::new();
            labels.insert(cx.id(), cx.node()?.label);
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
            next.seen.insert(cx.dest_id());
            next.labels.insert(cx.dest_id(), dest.label);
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
        outgoing_index: Vec<Vec<NodeId>>,
        node_cache: Vec<OnceLock<Account>>,
        edge_cache: Vec<OnceLock<Transfer>>,
        outgoing_cache: Vec<OnceLock<Vec<OutgoingEdge>>>,
        node_loads: RefCell<BTreeSet<NodeId>>,
        edge_loads: RefCell<BTreeSet<NodeId>>,
        outgoing_loads: RefCell<BTreeSet<NodeId>>,
    }

    impl CountingStore {
        fn new(nodes: Vec<Account>, edges: Vec<EdgeRow>) -> Self {
            let mut outgoing_index = vec![Vec::new(); nodes.len()];
            for (edge, row) in edges.iter().enumerate() {
                outgoing_index[usize::from(row.src)].push(NodeId(edge));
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
                        src: NodeId(0),
                        dest: NodeId(1),
                        payload: Transfer {
                            risk: 2,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: NodeId(1),
                        dest: NodeId(2),
                        payload: Transfer {
                            risk: 3,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: NodeId(2),
                        dest: NodeId(3),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: NodeId(3),
                        dest: NodeId(2),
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
                        src: NodeId(0),
                        dest: NodeId(1),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: NodeId(1),
                        dest: NodeId(0),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: NodeId(1),
                        dest: NodeId(2),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                ],
            )
        }

        fn loaded_nodes(&self) -> BTreeSet<NodeId> {
            self.node_loads.borrow().clone()
        }

        fn loaded_edges(&self) -> BTreeSet<NodeId> {
            self.edge_loads.borrow().clone()
        }

        fn loaded_outgoing(&self) -> BTreeSet<NodeId> {
            self.outgoing_loads.borrow().clone()
        }
    }

    impl GraphStore for CountingStore {
        type Node = Account;
        type Edge = Transfer;

        fn dense_node_count(&self) -> Option<usize> {
            Some(self.nodes.len())
        }

        fn outgoing(&self, src: NodeId) -> Result<&[OutgoingEdge], crate::GraphError> {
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

        fn node(&self, id: NodeId) -> Result<&Self::Node, crate::GraphError> {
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

        fn edge(&self, id: EdgeId) -> Result<&Self::Edge, crate::GraphError> {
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
            start_nodes: vec![NodeId(0)],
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
            path.nodes.iter().map(|node| node.id).collect::<Vec<_>>(),
            vec![NodeId(0), NodeId(1), NodeId(2)]
        );
        assert_eq!(
            path.edges.iter().map(|edge| edge.id).collect::<Vec<_>>(),
            vec![NodeId(0), NodeId(1)]
        );
        assert_eq!(path.state.total_risk, 5);
        assert_eq!(
            path.state.seen,
            BTreeSet::from([NodeId(0), NodeId(1), NodeId(2)])
        );
        assert_eq!(
            path.state.labels,
            BTreeMap::from([
                (NodeId(0), "start"),
                (NodeId(1), "middle"),
                (NodeId(2), "target")
            ])
        );
        assert!(path.nodes.iter().all(|node| node.state.is_none()));

        assert_eq!(
            store.loaded_nodes(),
            BTreeSet::from([NodeId(0), NodeId(1), NodeId(2)])
        );
        assert_eq!(store.loaded_edges(), BTreeSet::from([NodeId(0), NodeId(1)]));
        assert_eq!(
            store.loaded_outgoing(),
            BTreeSet::from([NodeId(0), NodeId(1)])
        );
        assert_eq!(result.stats.stopped_paths, 1);
    }

    #[test]
    fn default_start_resolution_checks_dense_bounds_and_id_width() {
        let store = CountingStore::line();
        assert_eq!(
            resolve_store_node(&store, NodeId(1)).unwrap(),
            Some(NodeIndex(1))
        );
        for id in [NodeId(store.nodes.len()), NodeId(u32::MAX as usize)] {
            assert_eq!(resolve_store_node(&store, id).unwrap(), None);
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
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            vec![NodeId(0), NodeId(1), NodeId(2)]
        );
        assert_eq!(result.stats.skipped_revisits, 1);
        assert_eq!(store.loaded_edges(), BTreeSet::from([NodeId(0), NodeId(2)]));
    }

    #[test]
    fn eager_graph_store_adapts_existing_graph_topology() {
        let graph = Graph::<()>::from_arrow(
            record_batch!(
                ("id", UInt64, [0, 1, 2]),
                ("kind", Utf8, ["start", "middle", "target"])
            )
            .unwrap(),
            record_batch!(
                ("id", UInt64, [0, 1]),
                ("src", UInt64, [0, 1]),
                ("dest", UInt64, [1, 2])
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
                start_nodes: vec![NodeId(0)],
                strategy: TraversalStrategy::BreadthFirst,
                ..SearchOptions::default()
            },
        )
        .unwrap();

        assert!(store.data.outgoing.get().is_none());
        assert_eq!(
            store.outgoing(NodeId(0)).unwrap(),
            [OutgoingEdge {
                edge: NodeId(0),
                dest: NodeId(1)
            }]
        );
        assert_eq!(
            result.paths[0]
                .nodes
                .iter()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            vec![NodeId(0), NodeId(1), NodeId(2)]
        );
        assert_eq!(
            result.paths[0]
                .edges
                .iter()
                .map(|edge| edge.id)
                .collect::<Vec<_>>(),
            vec![NodeId(0), NodeId(1)]
        );
    }
}
