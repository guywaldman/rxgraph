//! Pull-based native search. No work is scheduled between calls to `next`.
use super::{
    OwnedGraphPath, OwnedSearchResult, TargetOptions,
    algo::GraphSearchAdapter,
    engine::{
        RunConfig,
        cursor::{Cursor, GraphCursor},
    },
    kernel::{Kernel, PayloadCache},
    native::{self, NativeSearchAdapter},
    targets::TargetBackend,
};
use crate::{Graph, GraphPath, SearchOptions, SearchStats, StateRow};
use anyhow::{Result as AnyResult, bail};
use std::result::Result;
use std::{marker::PhantomData, sync::Arc};

/// An owned plugin session. Dispatch occurs once per batch, never per edge.
pub trait NativeBatchStream: Send {
    /// Returns up to `size` paths, or `None` after exhaustion. Zero is invalid.
    fn next_batch(&mut self, size: usize) -> Result<Option<OwnedSearchResult>, crate::GraphError>;
    fn stats(&self) -> SearchStats;
    fn close(&mut self);
}

/// A native graph cursor retaining typed state and borrowing graph identity.
pub struct GraphSearchStream<'g, K: Kernel> {
    graph: &'g Graph,
    kernel: Option<K>,
    cursor: SearchCursor<K::State, PayloadCache>,
    batch_size: usize,
}

impl Graph {
    /// Starts a native pull stream. `batch_size` is a positive maximum.
    pub fn search_batches<K: Kernel + Sync>(
        &self,
        kernel: K,
        options: SearchOptions,
        batch_size: usize,
    ) -> Result<GraphSearchStream<'_, K>, crate::GraphError>
    where
        K::State: Send + Sync,
    {
        if batch_size == 0 {
            return Err(crate::GraphError::message("batch_size must be at least 1"));
        }
        let (run, optimizations) = options.start();
        Ok(GraphSearchStream {
            graph: self,
            kernel: Some(kernel),
            cursor: SearchCursor::new(run, optimizations)?,
            batch_size,
        })
    }
}

impl<K: Kernel> GraphSearchStream<'_, K> {
    pub fn stats(&self) -> SearchStats {
        self.cursor.stats()
    }

    pub fn close(&mut self) {
        self.cursor.close();
        self.kernel = None;
    }
}

impl<'g, K: Kernel + Sync> Iterator for GraphSearchStream<'g, K>
where
    K::State: Send + Sync,
{
    type Item = Result<Vec<GraphPath<'g, K::State>>, crate::GraphError>;

    fn next(&mut self) -> Option<Self::Item> {
        let result = self.cursor.next_batch(
            GraphSearchAdapter {
                graph: self.graph,
                kernel: self.kernel.as_ref()?,
                project: |state: &K::State| Ok(state.clone()),
                output: PhantomData,
            },
            self.batch_size,
        );
        if result.is_err() || matches!(result, Ok(None)) {
            self.kernel = None;
        }
        result.map_err(Into::into).transpose()
    }
}

impl<K: Kernel> Drop for GraphSearchStream<'_, K> {
    fn drop(&mut self) {
        self.close();
    }
}

/// A pull search over a typed payload graph. Paths borrow the graph's payloads.
pub struct TypedSearchStream<'s, 'g, P, K: native::Kernel> {
    graph: &'s Graph<native::Native<'g, P>>,
    kernel: Option<K>,
    cursor: SearchCursor<K::State, ()>,
    batch_size: usize,
}

impl<'s, 'g, P, K> TypedSearchStream<'s, 'g, P, K>
where
    P: native::GraphStore<Node = K::Node, Edge = K::Edge>,
    K: native::Kernel,
{
    pub(crate) fn new(
        graph: &'s Graph<native::Native<'g, P>>,
        kernel: K,
        options: SearchOptions,
        batch_size: usize,
    ) -> AnyResult<Self> {
        if batch_size == 0 {
            bail!("batch_size must be at least 1");
        }
        let (run, optimizations) = options.start();
        Ok(Self {
            graph,
            kernel: Some(kernel),
            cursor: SearchCursor::new(run, optimizations)?,
            batch_size,
        })
    }

    pub fn stats(&self) -> SearchStats {
        let mut stats = self.cursor.stats();
        native::GraphStore::update_stats(self.graph.payloads(), &mut stats);
        stats
    }

    pub fn close(&mut self) {
        self.cursor.close();
        self.kernel = None;
    }
}

impl<'s, P, K> Iterator for TypedSearchStream<'s, '_, P, K>
where
    P: native::GraphStore<Node = K::Node, Edge = K::Edge> + Sync,
    K: native::Kernel + Sync,
    K::Node: Sync + 's,
    K::Edge: Sync + 's,
    K::State: Send + Sync,
{
    type Item =
        Result<Vec<native::Path<'s, K::Node, K::Edge, K::State>>, crate::SearchError<K::Error>>;

    fn next(&mut self) -> Option<Self::Item> {
        let result = self.cursor.next_batch(
            NativeSearchAdapter {
                store: self.graph,
                kernel: self.kernel.as_ref()?,
                materialize: native::materialize_native,
                materialize_target: native::materialize_native_target,
                materialize_lazy: native::materialize_native_lazy,
            },
            self.batch_size,
        );
        if result.is_err() || matches!(result, Ok(None)) {
            self.kernel = None;
        }
        result.map_err(crate::error::search_error).transpose()
    }
}

pub(crate) struct SearchCursor<S, C> {
    cursor: CursorMode<S, C>,
    preparation: Option<RunConfig>,
    reverse: Option<super::targets::Reverse>,
}

enum CursorMode<S, C> {
    Direct(GraphCursor<S, C>),
    Target(GraphCursor<super::targets::TargetState<S>, C>, bool),
    Lazy(GraphCursor<super::lazy::LazyState<S>, C>, bool, bool),
}

impl<S: Clone, C> SearchCursor<S, C> {
    pub(crate) fn new(run: RunConfig, options: Option<TargetOptions>) -> AnyResult<Self> {
        let preparation = options
            .filter(|o| o.reverse && run.max_paths != Some(0))
            .map(|_| run.clone());
        let retain_history = run.intermediate_states;
        let cursor = match options {
            None => CursorMode::Direct(GraphCursor::new(run)?),
            Some(options) if matches!(options.evaluation, super::Evaluation::Incremental) => {
                CursorMode::Target(GraphCursor::new(run)?, options.release_expanded)
            }
            Some(options) => CursorMode::Lazy(
                GraphCursor::new(run)?,
                retain_history,
                options.release_expanded,
            ),
        };
        Ok(Self {
            cursor,
            preparation,
            reverse: None,
        })
    }

    pub(crate) fn stats(&self) -> SearchStats {
        match &self.cursor {
            CursorMode::Direct(c) => c.stats(),
            CursorMode::Target(c, _) => c.stats(),
            CursorMode::Lazy(c, ..) => c.stats(),
        }
    }

    pub(crate) fn close(&mut self) {
        match &mut self.cursor {
            CursorMode::Direct(c) => c.close(),
            CursorMode::Target(c, _) => c.close(),
            CursorMode::Lazy(c, ..) => c.close(),
        }
        self.reverse = None;
        self.preparation = None;
    }

    pub(crate) fn next_batch<A>(
        &mut self,
        adapter: A,
        size: usize,
    ) -> AnyResult<Option<Vec<A::Path>>>
    where
        A: TargetBackend<State = S, Cache = C> + Sync,
        S: Send + Sync,
        C: Send,
        A::Path: Send,
    {
        if size == 0 {
            self.close();
            bail!("batch_size must be at least 1");
        }
        let result = (|| {
            if let Some(run) = self.preparation.take() {
                self.reverse = super::targets::build_reverse_for(&adapter, &run, true)?;
            }
            match &mut self.cursor {
                CursorMode::Direct(c) => c.next_batch(&adapter, size),
                CursorMode::Target(c, release) => c.next_batch(
                    &super::targets::TargetAdapter {
                        inner: adapter,
                        reverse: self.reverse.as_ref(),
                        release: *release,
                    },
                    size,
                ),
                CursorMode::Lazy(c, retain_history, release) => c.next_batch(
                    &super::lazy::LazyAdapter {
                        inner: adapter,
                        reverse: self.reverse.as_ref(),
                        retain_history: *retain_history,
                        release_expanded: *release,
                    },
                    size,
                ),
            }
        })();
        if result.is_err() || matches!(result, Ok(None)) {
            self.close();
        }
        result
    }
}

/// A native store cursor. Returned paths borrow the caller's store, not the cursor.
pub struct NativeSearchStream<
    's,
    K: native::Kernel,
    G: native::GraphStore<Node = K::Node, Edge = K::Edge>,
> {
    store: &'s G,
    kernel: K,
    cursor: NativeCursor<K::State>,
    batch_size: usize,
    preparation: Option<RunConfig>,
    reverse: Option<super::targets::Reverse>,
    options: Option<super::TargetOptions>,
    retain_history: bool,
}

enum NativeCursor<S> {
    Direct(Cursor<S, ()>),
    Target(Cursor<super::targets::TargetState<S>, ()>),
    Lazy(Cursor<super::lazy::LazyState<S>, ()>),
}
impl<'s, K: native::Kernel, G: native::GraphStore<Node = K::Node, Edge = K::Edge>>
    NativeSearchStream<'s, K, G>
{
    pub(crate) fn new(
        store: &'s G,
        kernel: K,
        run: SearchOptions,
        batch_size: usize,
    ) -> AnyResult<Self> {
        if batch_size == 0 {
            bail!("batch_size must be at least 1");
        }
        let (run, optimizations) = run.start();
        let preparation = optimizations.filter(|o| o.reverse).map(|_| run.clone());
        let retain_history = run.intermediate_states;
        let cursor = match optimizations.map(|o| o.evaluation) {
            None => NativeCursor::Direct(Cursor::new(run)?),
            Some(super::Evaluation::Incremental) => NativeCursor::Target(Cursor::new(run)?),
            Some(super::Evaluation::Lazy) => NativeCursor::Lazy(Cursor::new(run)?),
        };
        Ok(Self {
            store,
            kernel,
            cursor,
            batch_size,
            preparation,
            reverse: None,
            options: optimizations,
            retain_history,
        })
    }
    pub fn stats(&self) -> SearchStats {
        match &self.cursor {
            NativeCursor::Direct(c) => c.stats,
            NativeCursor::Target(c) => c.stats,
            NativeCursor::Lazy(c) => c.stats,
        }
    }
    pub fn close(&mut self) {
        match &mut self.cursor {
            NativeCursor::Direct(c) => c.close(),
            NativeCursor::Target(c) => c.close(),
            NativeCursor::Lazy(c) => c.close(),
        }
        self.reverse = None;
        self.preparation = None;
    }
}
impl<'s, K: native::Kernel, G: native::GraphStore<Node = K::Node, Edge = K::Edge>> Iterator
    for NativeSearchStream<'s, K, G>
where
    K::Node: 's,
    K::Edge: 's,
{
    type Item =
        Result<Vec<native::Path<'s, K::Node, K::Edge, K::State>>, crate::SearchError<K::Error>>;
    fn next(&mut self) -> Option<Self::Item> {
        let adapter = NativeSearchAdapter {
            store: self.store,
            kernel: &self.kernel,
            materialize: native::materialize_native::<G, K::State>,
            materialize_target: native::materialize_native_target::<G, K::State>,
            materialize_lazy: native::materialize_native_lazy::<G, K::State>,
        };
        if let Some(run) = self.preparation.take() {
            match super::targets::build_reverse_for(&adapter, &run, true) {
                Ok(reverse) => self.reverse = reverse,
                Err(err) => {
                    self.close();
                    return Some(Err(crate::error::search_error(err)));
                }
            }
        }
        let result = match &mut self.cursor {
            NativeCursor::Direct(cursor) => cursor.next_batch(&adapter, self.batch_size),
            NativeCursor::Target(cursor) => cursor.next_batch(
                &super::targets::TargetAdapter {
                    inner: adapter,
                    reverse: self.reverse.as_ref(),
                    release: self.options.unwrap().release_expanded,
                },
                self.batch_size,
            ),
            NativeCursor::Lazy(cursor) => cursor.next_batch(
                &super::lazy::LazyAdapter {
                    inner: adapter,
                    reverse: self.reverse.as_ref(),
                    retain_history: self.retain_history,
                    release_expanded: self.options.unwrap().release_expanded,
                },
                self.batch_size,
            ),
        };
        result.map_err(crate::error::search_error).transpose()
    }
}
impl<K: native::Kernel, G: native::GraphStore<Node = K::Node, Edge = K::Edge>> Drop
    for NativeSearchStream<'_, K, G>
{
    fn drop(&mut self) {
        self.close();
    }
}

pub(crate) fn owned_paths(paths: Vec<GraphPath<'_>>, stats: SearchStats) -> OwnedSearchResult {
    OwnedSearchResult {
        paths: paths
            .into_iter()
            .map(|path| OwnedGraphPath {
                nodes: path.nodes.into_iter().map(|id| id.into_owned()).collect(),
                edges: path.edges.into_iter().map(|id| id.into_owned()).collect(),
                state: path.state,
                intermediate_states: path.intermediate_states,
            })
            .collect(),
        stats,
    }
}

pub(crate) fn graph_stream<K, F>(
    graph: Arc<Graph>,
    kernel: K,
    encode: Arc<F>,
    run: SearchOptions,
) -> Result<Box<dyn NativeBatchStream>, crate::GraphError>
where
    K: Kernel + Send + Sync + 'static,
    K::State: Send + Sync + Clone,
    F: Fn(&K::State) -> Result<StateRow, crate::GraphError> + Send + Sync + 'static,
{
    struct Stream<K: Kernel, F> {
        graph: Arc<Graph>,
        kernel: K,
        encode: Arc<F>,
        cursor: SearchCursor<K::State, PayloadCache>,
    }
    impl<K, F> NativeBatchStream for Stream<K, F>
    where
        K: Kernel + Send + Sync + 'static,
        K::State: Send + Sync + Clone,
        F: Fn(&K::State) -> Result<StateRow, crate::GraphError> + Send + Sync + 'static,
    {
        fn next_batch(
            &mut self,
            size: usize,
        ) -> Result<Option<OwnedSearchResult>, crate::GraphError> {
            let adapter = GraphSearchAdapter {
                graph: self.graph.as_ref(),
                kernel: &self.kernel,
                project: |state: &K::State| (self.encode)(state).map_err(Into::into),
                output: PhantomData,
            };
            Ok(self
                .cursor
                .next_batch(adapter, size)?
                .map(|paths| owned_paths(paths, self.cursor.stats())))
        }
        fn stats(&self) -> SearchStats {
            self.cursor.stats()
        }
        fn close(&mut self) {
            self.cursor.close();
        }
    }
    let (run, optimizations) = run.start();
    Ok(managed(Stream {
        graph,
        kernel,
        encode,
        cursor: SearchCursor::new(run, optimizations)?,
    }))
}

// Dropping the concrete session releases graph ownership and lazy caches on close,
// exhaustion, or error, even if a Rust caller retains the boxed stream itself.
pub(crate) fn managed<S: NativeBatchStream + 'static>(stream: S) -> Box<dyn NativeBatchStream> {
    struct Managed<S: NativeBatchStream> {
        inner: Option<S>,
        stats: SearchStats,
    }
    impl<S: NativeBatchStream> NativeBatchStream for Managed<S> {
        fn next_batch(
            &mut self,
            size: usize,
        ) -> Result<Option<OwnedSearchResult>, crate::GraphError> {
            let Some(inner) = &mut self.inner else {
                return Ok(None);
            };
            let result = inner.next_batch(size);
            self.stats = inner.stats();
            if result.is_err() || matches!(result, Ok(None)) {
                self.close();
            }
            result
        }
        fn stats(&self) -> SearchStats {
            self.stats
        }
        fn close(&mut self) {
            if let Some(mut inner) = self.inner.take() {
                self.stats = inner.stats();
                inner.close();
            }
        }
    }
    impl<S: NativeBatchStream> Drop for Managed<S> {
        fn drop(&mut self) {
            self.close();
        }
    }
    Box::new(Managed {
        inner: Some(stream),
        stats: SearchStats::default(),
    })
}

/// Defer payload decoding and file setup until the first pull. Closing before
/// that pull drops the initializer and all of its retained graph ownership.
pub(crate) fn deferred<F>(initialize: F) -> Box<dyn NativeBatchStream>
where
    F: FnOnce() -> AnyResult<Box<dyn NativeBatchStream>> + Send + 'static,
{
    struct Deferred<F> {
        initialize: Option<F>,
        inner: Option<Box<dyn NativeBatchStream>>,
    }
    impl<F> NativeBatchStream for Deferred<F>
    where
        F: FnOnce() -> AnyResult<Box<dyn NativeBatchStream>> + Send,
    {
        fn next_batch(
            &mut self,
            size: usize,
        ) -> Result<Option<OwnedSearchResult>, crate::GraphError> {
            if size == 0 {
                return Err(crate::GraphError::message("batch_size must be at least 1"));
            }
            if let Some(initialize) = self.initialize.take() {
                self.inner = Some(initialize()?);
            }
            match &mut self.inner {
                Some(inner) => inner.next_batch(size),
                None => Ok(None),
            }
        }
        fn stats(&self) -> SearchStats {
            self.inner
                .as_ref()
                .map_or_else(SearchStats::default, |s| s.stats())
        }
        fn close(&mut self) {
            self.initialize = None;
            if let Some(inner) = &mut self.inner {
                inner.close();
            }
            self.inner = None;
        }
    }
    managed(Deferred {
        initialize: Some(initialize),
        inner: None,
    })
}
