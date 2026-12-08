//! On-demand topology and payloads for graphs without a finite input table.

use std::{
    cell::{OnceCell, RefCell},
    collections::HashMap,
    hash::Hash,
    result::Result,
};

use super::{FirstResult, GraphStore, Kernel, NativeSearchStream, OutgoingEdge, SearchResult};
use crate::{EdgeId, EdgeIndex, GraphError, NodeId, NodeIndex, SearchError, SearchOptions};

/// A graph whose outgoing edges are generated as nodes are reached.
///
/// `neighbors` returns destination payloads. Use [`Self::with_edges`] when
/// edges also carry payloads. Node equality and hashing define identity: when
/// a node is encountered again, its first payload is retained. Each discovered
/// node is cloned for the identity map. Generated nodes and edges are cached
/// for the lifetime of the graph, so the callback should be deterministic and
/// memory grows with the explored region. Paths borrow those payloads and remain
/// valid while the graph is alive. Use a depth or time limit if a search may
/// otherwise explore an unbounded graph without finding a result.
///
/// Each search takes its starting node payloads directly, including nodes not
/// yet encountered. Leave `SearchOptions::start_nodes` empty for these searches;
/// implicit graphs assign their own graph-local IDs. Searches are serial and
/// the graph is not `Sync`.
pub struct ImplicitGraph<N, E, F> {
    nodes: StableRows<Node<N>>,
    edges: StableRows<E>,
    ids: RefCell<HashMap<N, NodeIndex>>,
    neighbors: F,
}

impl<N> ImplicitGraph<N, (), fn(&N) -> Result<Vec<(N, ())>, GraphError>>
where
    N: Eq + Hash + Clone,
{
    /// Create a graph with unit edge payloads from a neighbor function.
    #[allow(clippy::type_complexity)]
    pub fn new<F>(
        neighbors: F,
    ) -> ImplicitGraph<N, (), impl Fn(&N) -> Result<Vec<(N, ())>, GraphError>>
    where
        F: Fn(&N) -> Result<Vec<N>, GraphError>,
    {
        ImplicitGraph::with_edges(move |node| {
            Ok(neighbors(node)?
                .into_iter()
                .map(|node| (node, ()))
                .collect())
        })
    }
}

struct Node<N> {
    payload: N,
    outgoing: OnceCell<Vec<OutgoingEdge>>,
}

impl<N, E, F> ImplicitGraph<N, E, F>
where
    N: Eq + Hash + Clone,
    F: Fn(&N) -> Result<Vec<(N, E)>, GraphError>,
{
    /// Create a graph from a function returning `(destination, edge_payload)` pairs.
    pub fn with_edges(neighbors: F) -> Self {
        Self {
            nodes: StableRows::default(),
            edges: StableRows::default(),
            ids: RefCell::new(HashMap::new()),
            neighbors,
        }
    }

    fn options(
        &self,
        starts: impl IntoIterator<Item = N>,
        mut options: SearchOptions,
    ) -> Result<SearchOptions, GraphError> {
        if !options.start_nodes.is_empty() {
            return Err(GraphError::message(
                "pass implicit graph start nodes directly to the search, not through SearchOptions",
            ));
        }
        options.start_nodes = starts
            .into_iter()
            .map(|node| self.intern(node).map(Into::into))
            .collect::<Result<_, _>>()?;
        options.parallel = false;
        Ok(options)
    }

    fn intern(&self, payload: N) -> Result<NodeIndex, GraphError> {
        let mut ids = self.ids.borrow_mut();
        if let Some(&id) = ids.get(&payload) {
            return Ok(id);
        }
        let id = NodeIndex::try_from(ids.len()).map_err(GraphError::new)?;
        if id == NodeIndex::MAX {
            return Err(GraphError::message("too many nodes for u32 internal IDs"));
        }
        self.nodes.push(Node {
            payload: payload.clone(),
            outgoing: OnceCell::new(),
        });
        ids.insert(payload, id);
        Ok(id)
    }

    /// Search from the supplied starting node payloads.
    #[allow(clippy::type_complexity)]
    pub fn search<K>(
        &self,
        starts: impl IntoIterator<Item = N>,
        kernel: K,
        options: SearchOptions,
    ) -> Result<SearchResult<'_, N, E, K::State>, SearchError<K::Error>>
    where
        K: Kernel<Node = N, Edge = E>,
    {
        super::search(
            self,
            kernel,
            self.options(starts, options).map_err(SearchError::Graph)?,
        )
    }

    /// Search using an initial state and transition function instead of a kernel type.
    /// Each start receives a clone of `initial`.
    #[allow(clippy::type_complexity)]
    pub fn search_with<S, T, X>(
        &self,
        starts: impl IntoIterator<Item = N>,
        initial: S,
        transition: T,
        options: SearchOptions,
    ) -> Result<SearchResult<'_, N, E, S>, SearchError<X>>
    where
        S: Clone,
        X: std::error::Error + Send + Sync + 'static,
        T: Fn(&super::EdgeCtx<'_, '_, N, E, S>) -> Result<crate::Transition<S>, X>,
    {
        self.search(
            starts,
            super::payload::ClosureKernel::new(initial, transition),
            options,
        )
    }

    /// Find the first path in breadth-first order.
    #[allow(clippy::type_complexity)]
    pub fn search_first<K>(
        &self,
        starts: impl IntoIterator<Item = N>,
        kernel: K,
        options: SearchOptions,
    ) -> Result<FirstResult<'_, N, E, K::State>, SearchError<K::Error>>
    where
        K: Kernel<Node = N, Edge = E>,
    {
        super::search_first(
            self,
            kernel,
            self.options(starts, options).map_err(SearchError::Graph)?,
        )
    }

    /// Pull batches lazily; closing a stream does not clear generated rows.
    pub fn search_batches<K>(
        &self,
        starts: impl IntoIterator<Item = N>,
        kernel: K,
        options: SearchOptions,
        batch_size: usize,
    ) -> Result<NativeSearchStream<'_, K, Self>, GraphError>
    where
        K: Kernel<Node = N, Edge = E>,
    {
        super::search_batches(self, kernel, self.options(starts, options)?, batch_size)
    }
}

impl<N, E, F> GraphStore for ImplicitGraph<N, E, F>
where
    N: Eq + Hash + Clone,
    F: Fn(&N) -> Result<Vec<(N, E)>, GraphError>,
{
    type Node = N;
    type Edge = E;

    fn contains_node(&self, id: NodeId) -> Result<bool, GraphError> {
        Ok(u32::try_from(id.0)
            .ok()
            .is_some_and(|index| self.nodes.get(index).is_some()))
    }

    fn node(&self, id: NodeId) -> Result<&N, GraphError> {
        self.nodes
            .get(u32::try_from(id.0).map_err(GraphError::new)?)
            .map(|node| &node.payload)
            .ok_or_else(|| GraphError::message(format!("unknown node {id}")))
    }

    fn edge(&self, id: EdgeId) -> Result<&E, GraphError> {
        self.edges
            .get(u32::try_from(id.0).map_err(GraphError::new)?)
            .ok_or_else(|| GraphError::message(format!("unknown edge {id}")))
    }

    fn outgoing(&self, src: NodeId) -> Result<&[OutgoingEdge], GraphError> {
        let node = self
            .nodes
            .get(u32::try_from(src.0).map_err(GraphError::new)?)
            .ok_or_else(|| GraphError::message(format!("unknown node {src}")))?;
        if let Some(edges) = node.outgoing.get() {
            return Ok(edges);
        }
        let generated = (self.neighbors)(&node.payload)?;
        let mut outgoing = Vec::with_capacity(generated.len());
        for (destination, payload) in generated {
            let dest = self.intern(destination)?;
            let edge = EdgeIndex::try_from(self.edges.len()).map_err(GraphError::new)?;
            self.edges.push(payload);
            outgoing.push(OutgoingEdge {
                edge: edge.into(),
                dest: dest.into(),
            });
        }
        Ok(node.outgoing.get_or_init(|| outgoing))
    }
}

/// Append-only owned rows with stable addresses, including for zero-sized types.
struct StableRows<T>(RefCell<Vec<Box<T>>>);

impl<T> Default for StableRows<T> {
    fn default() -> Self {
        Self(RefCell::new(Vec::new()))
    }
}

impl<T> StableRows<T> {
    fn len(&self) -> usize {
        self.0.borrow().len()
    }

    fn push(&self, value: T) {
        self.0.borrow_mut().push(Box::new(value));
    }

    fn get(&self, id: u32) -> Option<&T> {
        let rows = self.0.borrow();
        let ptr: *const T = rows.get(id as usize)?.as_ref();
        // Rows are boxed, never removed or mutably accessed, and owned by self.
        // Moving boxes in the vector cannot move their contents. The returned
        // reference cannot outlive self, so all rows remain allocated while it
        // is in use; dropping self drops every payload normally.
        Some(unsafe { &*ptr })
    }
}
