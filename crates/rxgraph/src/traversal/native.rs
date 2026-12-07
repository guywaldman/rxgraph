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
    graph::{Edge, EdgeIndex, Graph, GraphId, Node, NodeIndex},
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
    ) -> impl Iterator<Item = Result<Node<super::ArrowRow<'_>>, crate::GraphError>> + '_ {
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
    ) -> impl Iterator<Item = Result<Edge<super::ArrowRow<'_>>, crate::GraphError>> + '_ {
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

    /// Read an in-memory node payload by graph-local ID.
    pub fn node_at(
        &self,
        node: impl Into<GraphId>,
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

    /// Read an in-memory edge payload by graph-local ID.
    pub fn edge_at(
        &self,
        edge: impl Into<GraphId>,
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
    fn contains_node(&self, id: GraphId) -> Result<bool, crate::GraphError> {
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
    fn outgoing(&self, _src: GraphId) -> Result<&[OutgoingEdge], crate::GraphError> {
        Err(crate::GraphError::message(
            "this store does not provide adjacency",
        ))
    }

    /// Borrow edge and destination IDs in the same order as `outgoing`.
    /// Both slices must have equal lengths. Return `None` to use `outgoing`.
    fn outgoing_columns(&self, _src: GraphId) -> Option<(&[GraphId], &[GraphId])> {
        None
    }

    /// Optional hook for stores that can batch-load outgoing topology.
    fn prefetch_outgoing(&self, _nodes: &[GraphId]) -> Result<(), crate::GraphError> {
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
        _sources: &[GraphId],
    ) -> Result<(), crate::GraphError> {
        Ok(())
    }

    /// Add store-specific counters to a search's statistics.
    fn update_stats(&self, _stats: &mut SearchStats) {}

    /// Native node payload for `id`.
    fn node(&self, id: GraphId) -> Result<&Self::Node, crate::GraphError>;

    /// Native edge payload for `id`.
    fn edge(&self, id: GraphId) -> Result<&Self::Edge, crate::GraphError>;
}

fn resolve_store_node(
    store: &(impl GraphStore + ?Sized),
    id: GraphId,
) -> Result<Option<NodeIndex>, crate::GraphError> {
    let Ok(index) = NodeIndex::try_from(id.0) else {
        return Ok(None);
    };
    if index == NodeIndex::MAX {
        return Ok(None);
    }
    Ok(store.contains_node(id)?.then_some(index))
}

fn resolve_store_edge(store: &(impl GraphStore + ?Sized), id: GraphId) -> Option<EdgeIndex> {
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
    pub edge: GraphId,
    /// Internal destination node row ID.
    pub dest: GraphId,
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

    /// Graph-local ID of the starting node.
    pub fn id(&self) -> GraphId {
        self.node.into()
    }

    /// The backing graph, when this store has one.
    pub fn graph(&self) -> Option<&'a Graph> {
        self.store.graph()
    }

    /// Read any node payload by graph-local ID. Lazy stores load it on demand.
    pub fn node_at(&self, node: impl Into<GraphId>) -> Result<&'a N, crate::GraphError> {
        let node = node.into();
        let index = resolve_store_node(self.store, node)?
            .ok_or_else(|| crate::GraphError::message(format!("unknown node {node}")))?;
        self.store.node(index.into())
    }

    /// Read any edge payload by graph-local ID. Lazy stores load it on demand.
    pub fn edge_at(&self, edge: impl Into<GraphId>) -> Result<&'a E, crate::GraphError> {
        let edge = edge.into();
        let index = resolve_store_edge(self.store, edge)
            .ok_or_else(|| crate::GraphError::message(format!("unknown edge {edge}")))?;
        self.store.edge(index.into())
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
        node: impl Into<GraphId>,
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
    ) -> Result<&'i [GraphId], crate::GraphError> {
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

    /// Graph-local source node ID.
    pub fn src_id(&self) -> GraphId {
        self.src.into()
    }

    /// Graph-local destination node ID.
    pub fn dest_id(&self) -> GraphId {
        self.dest.into()
    }

    /// Graph-local edge ID.
    pub fn edge_id(&self) -> GraphId {
        self.edge.into()
    }

    /// The backing graph, when this store has one.
    pub fn graph(&self) -> Option<&'store Graph> {
        self.store.graph()
    }

    /// Read any node payload by graph-local ID. Lazy stores load it on demand.
    pub fn node_at(&self, node: impl Into<GraphId>) -> Result<&'store N, crate::GraphError> {
        let node = node.into();
        let index = resolve_store_node(self.store, node)?
            .ok_or_else(|| crate::GraphError::message(format!("unknown node {node}")))?;
        self.store.node(index.into())
    }

    /// Read any edge payload by graph-local ID. Lazy stores load it on demand.
    pub fn edge_at(&self, edge: impl Into<GraphId>) -> Result<&'store E, crate::GraphError> {
        let edge = edge.into();
        let index = resolve_store_edge(self.store, edge)
            .ok_or_else(|| crate::GraphError::message(format!("unknown edge {edge}")))?;
        self.store.edge(index.into())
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
        node: impl Into<GraphId>,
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
    ) -> Result<&'i [GraphId], crate::GraphError> {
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
    ) -> Result<Option<Cow<'a, [GraphId]>>, Self::Error> {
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
    pub id: GraphId,
    /// Native node payload.
    pub payload: &'a N,
    /// Optional path-local state at this node.
    pub state: Option<S>,
}

/// One edge in a returned native path.
#[derive(Debug, Clone, PartialEq)]
pub struct PathEdge<'a, E> {
    /// Graph-local edge ID.
    pub id: GraphId,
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

    fn node_index(&self, external: GraphId) -> AnyResult<Option<NodeIndex>> {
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
            let mut ids = [GraphId(0); STACK_CAPACITY];
            for (id, node) in ids.iter_mut().zip(nodes) {
                *id = (*node).into();
            }
            self.store
                .prefetch_outgoing(&ids[..nodes.len()])
                .map_err(Into::into)
        } else {
            let ids: Vec<_> = nodes.iter().copied().map(GraphId::from).collect();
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
            let (edges, dests) = graph.repo.outgoing_slice(node);
            for (&edge, &dest) in edges[start..end].iter().zip(&dests[start..end]) {
                if !visit(edge, dest)? {
                    break;
                }
            }
            return Ok(());
        }
        let mut visit_ids = |edge: GraphId, dest: GraphId| -> AnyResult<bool> {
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
                id: id.into(),
                payload: store.node(id.into())?,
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
                id: id.into(),
                payload: store.edge(id.into())?,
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
        src: GraphId,
        dest: GraphId,
        payload: Transfer,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RiskState {
        total_risk: u64,
        seen: BTreeSet<GraphId>,
        labels: BTreeMap<GraphId, &'static str>,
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
        outgoing_index: Vec<Vec<GraphId>>,
        node_cache: Vec<OnceLock<Account>>,
        edge_cache: Vec<OnceLock<Transfer>>,
        outgoing_cache: Vec<OnceLock<Vec<OutgoingEdge>>>,
        node_loads: RefCell<BTreeSet<GraphId>>,
        edge_loads: RefCell<BTreeSet<GraphId>>,
        outgoing_loads: RefCell<BTreeSet<GraphId>>,
    }

    impl CountingStore {
        fn new(nodes: Vec<Account>, edges: Vec<EdgeRow>) -> Self {
            let mut outgoing_index = vec![Vec::new(); nodes.len()];
            for (edge, row) in edges.iter().enumerate() {
                outgoing_index[usize::from(row.src)].push(GraphId(edge));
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
                        src: GraphId(0),
                        dest: GraphId(1),
                        payload: Transfer {
                            risk: 2,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: GraphId(1),
                        dest: GraphId(2),
                        payload: Transfer {
                            risk: 3,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: GraphId(2),
                        dest: GraphId(3),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: GraphId(3),
                        dest: GraphId(2),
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
                        src: GraphId(0),
                        dest: GraphId(1),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: GraphId(1),
                        dest: GraphId(0),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                    EdgeRow {
                        src: GraphId(1),
                        dest: GraphId(2),
                        payload: Transfer {
                            risk: 1,
                            allowed: true,
                        },
                    },
                ],
            )
        }

        fn loaded_nodes(&self) -> BTreeSet<GraphId> {
            self.node_loads.borrow().clone()
        }

        fn loaded_edges(&self) -> BTreeSet<GraphId> {
            self.edge_loads.borrow().clone()
        }

        fn loaded_outgoing(&self) -> BTreeSet<GraphId> {
            self.outgoing_loads.borrow().clone()
        }
    }

    impl GraphStore for CountingStore {
        type Node = Account;
        type Edge = Transfer;

        fn dense_node_count(&self) -> Option<usize> {
            Some(self.nodes.len())
        }

        fn outgoing(&self, src: GraphId) -> Result<&[OutgoingEdge], crate::GraphError> {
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

        fn node(&self, id: GraphId) -> Result<&Self::Node, crate::GraphError> {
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

        fn edge(&self, id: GraphId) -> Result<&Self::Edge, crate::GraphError> {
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
            start_nodes: vec![GraphId(0)],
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
            vec![GraphId(0), GraphId(1), GraphId(2)]
        );
        assert_eq!(
            path.edges.iter().map(|edge| edge.id).collect::<Vec<_>>(),
            vec![GraphId(0), GraphId(1)]
        );
        assert_eq!(path.state.total_risk, 5);
        assert_eq!(
            path.state.seen,
            BTreeSet::from([GraphId(0), GraphId(1), GraphId(2)])
        );
        assert_eq!(
            path.state.labels,
            BTreeMap::from([
                (GraphId(0), "start"),
                (GraphId(1), "middle"),
                (GraphId(2), "target")
            ])
        );
        assert!(path.nodes.iter().all(|node| node.state.is_none()));

        assert_eq!(
            store.loaded_nodes(),
            BTreeSet::from([GraphId(0), GraphId(1), GraphId(2)])
        );
        assert_eq!(
            store.loaded_edges(),
            BTreeSet::from([GraphId(0), GraphId(1)])
        );
        assert_eq!(
            store.loaded_outgoing(),
            BTreeSet::from([GraphId(0), GraphId(1)])
        );
        assert_eq!(result.stats.stopped_paths, 1);
    }

    #[test]
    fn default_start_resolution_checks_dense_bounds_and_id_width() {
        let store = CountingStore::line();
        assert_eq!(
            resolve_store_node(&store, GraphId(1)).unwrap(),
            Some(NodeIndex(1))
        );
        for id in [GraphId(store.nodes.len()), GraphId(u32::MAX as usize)] {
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
            vec![GraphId(0), GraphId(1), GraphId(2)]
        );
        assert_eq!(result.stats.skipped_revisits, 1);
        assert_eq!(
            store.loaded_edges(),
            BTreeSet::from([GraphId(0), GraphId(2)])
        );
    }

    #[test]
    fn eager_graph_store_adapts_existing_graph_topology() {
        let graph = Graph::from_arrow(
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
                start_nodes: vec![GraphId(0)],
                strategy: TraversalStrategy::BreadthFirst,
                ..SearchOptions::default()
            },
        )
        .unwrap();

        assert!(store.data.outgoing.get().is_none());
        assert_eq!(
            store.outgoing(GraphId(0)).unwrap(),
            [OutgoingEdge {
                edge: GraphId(0),
                dest: GraphId(1)
            }]
        );
        assert_eq!(
            result.paths[0]
                .nodes
                .iter()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            vec![GraphId(0), GraphId(1), GraphId(2)]
        );
        assert_eq!(
            result.paths[0]
                .edges
                .iter()
                .map(|edge| edge.id)
                .collect::<Vec<_>>(),
            vec![GraphId(0), GraphId(1)]
        );
    }
}
