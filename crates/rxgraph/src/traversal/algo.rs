use std::marker::PhantomData;
use std::result::Result;

use anyhow::{Context, Result as AnyResult};

use crate::{
    DslKernel, StateRow,
    graph::{EdgeIndex, Graph, NodeIndex},
    traversal::{
        EdgeCtx, FirstResult, GraphPath, Kernel, SearchOptions, SearchResult, Transition,
        engine::{self, Candidate, PathEntry, SearchAdapter},
        kernel::PayloadCache,
    },
};

mod sealed {
    pub trait Sealed {}
}

/// A kernel accepted by graph search.
///
/// Implement [`Kernel`] for a Rust kernel, or pass a [`DslKernel`].
pub trait SearchKernel: sealed::Sealed {
    /// The state returned with each path.
    type State;

    #[doc(hidden)]
    fn run(
        self,
        graph: &Graph,
        options: SearchOptions,
    ) -> Result<SearchResult<'_, Self::State>, crate::GraphError>;
}

impl Graph {
    /// Breadth-first traversal with a callback for each newly discovered node.
    /// The context is the same as in `search_with`, with unit state. Nodes are
    /// visited once globally; the starting node has no incoming callback.
    pub fn bfs_with<'id>(
        &self,
        start: impl Into<crate::GraphId<'id>>,
        max_depth: Option<usize>,
        mut visit: impl FnMut(&EdgeCtx<'_, ()>),
    ) -> Result<Vec<crate::GraphId<'_>>, crate::GraphError> {
        let cache = PayloadCache::new();
        self.bfs_observe(start, max_depth, |candidate| {
            visit(&EdgeCtx::new(self, candidate, &(), &cache));
        })
    }

    /// Depth-first traversal with a callback for each newly discovered node.
    /// The context is the same as in `search_with`, with unit state. Nodes are
    /// visited once globally; the starting node has no incoming callback.
    pub fn dfs_with<'id>(
        &self,
        start: impl Into<crate::GraphId<'id>>,
        max_depth: Option<usize>,
        mut visit: impl FnMut(&EdgeCtx<'_, ()>),
    ) -> Result<Vec<crate::GraphId<'_>>, crate::GraphError> {
        let cache = PayloadCache::new();
        self.dfs_observe(start, max_depth, |candidate| {
            visit(&EdgeCtx::new(self, candidate, &(), &cache));
        })
    }

    /// Search using an initial state and transition function instead of a kernel type.
    /// Each start receives a clone of `initial`; `options` selects BFS or DFS.
    pub fn search_with<S, F>(
        &self,
        initial: S,
        transition: F,
        options: SearchOptions,
    ) -> Result<SearchResult<'_, S>, crate::GraphError>
    where
        S: Clone + Send + Sync,
        F: Fn(&EdgeCtx<'_, S>) -> Result<Transition<S>, crate::GraphError> + Sync,
    {
        self.search(
            ClosureKernel {
                initial,
                transition,
            },
            options,
        )
    }

    /// Searches from the configured start nodes with a Rust or DSL kernel.
    ///
    /// Returned paths use external graph IDs. Rust kernels are statically
    /// dispatched, and a DSL kernel binds its expressions once per search.
    pub fn search<K: SearchKernel>(
        &self,
        kernel: K,
        options: SearchOptions,
    ) -> Result<SearchResult<'_, K::State>, crate::GraphError> {
        kernel.run(self, options)
    }

    /// Returns the shallowest matching path in stable start and edge order.
    pub fn search_first<K: SearchKernel>(
        &self,
        kernel: K,
        options: SearchOptions,
    ) -> Result<FirstResult<'_, K::State>, crate::GraphError> {
        Ok(self.search(kernel, options.first())?.into_first())
    }
}

struct ClosureKernel<F, S> {
    initial: S,
    transition: F,
}

impl<F, S> Kernel for ClosureKernel<F, S>
where
    S: Clone,
    F: Fn(&EdgeCtx<'_, S>) -> Result<Transition<S>, crate::GraphError>,
{
    type State = S;

    fn initial_state(&self, _: &Graph, _: NodeIndex) -> Result<S, crate::GraphError> {
        Ok(self.initial.clone())
    }

    fn transition(&self, cx: &EdgeCtx<'_, S>) -> Result<Transition<S>, crate::GraphError> {
        (self.transition)(cx)
    }
}

impl sealed::Sealed for DslKernel {}

impl SearchKernel for DslKernel {
    type State = StateRow;

    fn run(
        self,
        graph: &Graph,
        options: SearchOptions,
    ) -> Result<SearchResult<'_>, crate::GraphError> {
        let (run, optimizations) = options.start();
        if optimizations.is_some() {
            return Err(crate::GraphError::message(
                "target optimizations require a native kernel",
            ));
        }
        run.deadline.check()?;
        let kernel = self.bind(graph)?;
        let adapter = GraphSearchAdapter {
            graph,
            kernel: &kernel,
            project: |state: &crate::dsl::StateValues| Ok(kernel.state_row(state)),
            output: PhantomData,
        };
        let result = engine::search(&adapter, run)?;
        Ok(SearchResult {
            paths: result.paths,
            stats: result.stats,
        })
    }
}

impl<K: Kernel + Sync> sealed::Sealed for K where K::State: Send + Sync + Clone {}

impl<K: Kernel + Sync> SearchKernel for K
where
    K::State: Send + Sync + Clone,
{
    type State = K::State;

    fn run(
        self,
        graph: &Graph,
        options: SearchOptions,
    ) -> Result<SearchResult<'_, K::State>, crate::GraphError> {
        let (run, optimizations) = options.start();
        let adapter = GraphSearchAdapter {
            graph,
            kernel: &self,
            project: |state: &K::State| Ok(state.clone()),
            output: PhantomData,
        };
        let result = super::targets::search(adapter, run, optimizations)?;
        Ok(SearchResult {
            paths: result.paths,
            stats: result.stats,
        })
    }
}

pub(crate) struct GraphSearchAdapter<'g, 'k, K, P, O> {
    pub(crate) graph: &'g Graph,
    pub(crate) kernel: &'k K,
    pub(crate) project: P,
    pub(crate) output: PhantomData<fn() -> O>,
}

impl<'g, 'k, K, P, O> SearchAdapter for GraphSearchAdapter<'g, 'k, K, P, O>
where
    K: Kernel,
    P: Fn(&K::State) -> AnyResult<O>,
{
    type State = K::State;
    type Path = GraphPath<'g, O>;
    type Cache = PayloadCache;

    fn node_index(&self, external: crate::GraphId<'_>) -> AnyResult<Option<NodeIndex>> {
        Ok(self.graph.repo.internal_node(external))
    }

    fn initial_state(&self, node: NodeIndex) -> AnyResult<Self::State> {
        self.kernel
            .initial_state(self.graph, node)
            .map_err(Into::into)
    }

    fn dense_node_count(&self) -> Option<usize> {
        Some(self.graph.node_count())
    }

    fn out_degree(&self, node: NodeIndex) -> AnyResult<usize> {
        Ok(self.graph.repo.outgoing_slice(node).0.len())
    }

    fn for_each_range<F>(
        &self,
        node: NodeIndex,
        start: usize,
        end: usize,
        mut visit: F,
    ) -> AnyResult<()>
    where
        F: FnMut(EdgeIndex, NodeIndex) -> AnyResult<bool>,
    {
        let (edges, dests) = self.graph.repo.outgoing_slice(node);
        for (&edge, &dest) in edges[start..end].iter().zip(&dests[start..end]) {
            if !visit(edge, dest)? {
                break;
            }
        }
        Ok(())
    }

    fn make_cache(&self) -> Self::Cache {
        PayloadCache::new()
    }

    fn eval_edge(
        &self,
        candidate: Candidate,
        state: &Self::State,
        cache: &Self::Cache,
    ) -> AnyResult<Option<(Self::State, super::engine::Action)>> {
        let cx = EdgeCtx::new(self.graph, candidate, state, cache);
        Ok(match self.kernel.transition(&cx)? {
            Transition::Reject => None,
            Transition::Continue(state) => Some((state, super::engine::Action::Continue)),
            Transition::Yield(state) => Some((state, super::engine::Action::Yield)),
            Transition::Complete(state) => Some((state, super::engine::Action::Complete)),
        })
    }

    fn materialize(
        &self,
        arena: &[PathEntry<Self::State>],
        path: usize,
        intermediate_states: bool,
    ) -> AnyResult<Self::Path> {
        materialize_path(self.graph, arena, path, intermediate_states, &self.project)
    }
}

pub(crate) fn materialize_path<'g, S, O>(
    graph: &'g Graph,
    arena: &[PathEntry<S>],
    path: usize,
    intermediate_states: bool,
    project: impl Fn(&S) -> AnyResult<O>,
) -> AnyResult<GraphPath<'g, O>> {
    let state = project(arena[path].state())?;
    let mut states = intermediate_states.then(|| Vec::with_capacity(arena[path].depth + 1));
    let (nodes, edges) = graph_path_ids(graph, arena, path, |entry| {
        if let Some(states) = &mut states {
            states.push(project(entry.state())?);
        }
        Ok(())
    })?;
    if let Some(states) = &mut states {
        states.reverse();
    }
    Ok(GraphPath {
        nodes,
        edges,
        state,
        intermediate_states: states,
    })
}

pub(super) fn graph_path_ids<'g, S>(
    graph: &'g Graph,
    arena: &[PathEntry<S>],
    path: usize,
    mut capture: impl FnMut(&PathEntry<S>) -> AnyResult<()>,
) -> AnyResult<(Vec<crate::GraphId<'g>>, Vec<crate::GraphId<'g>>)> {
    engine::collect_path(arena, path, |entry| {
        let node = graph
            .repo
            .external_node(entry.node)
            .context("path references missing node")?;
        let edge = entry
            .incoming_edge
            .map(|edge| {
                graph
                    .repo
                    .external_edge(edge)
                    .context("path references missing edge")
            })
            .transpose()?;
        capture(entry)?;
        Ok((node, edge))
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::{
        array::{UInt64Array, record_batch},
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };

    use super::*;
    use crate::{
        dsl::{DslExpr as e, DslKernel, Value},
        graph::{EDGE_DEST_COL, EDGE_SRC_COL, GraphId, ID_COL, Repo},
        traversal::{SearchStats, TraversalStrategy},
    };

    fn graph() -> Graph {
        Graph {
            repo: Repo::from_tables(
                record_batch!(
                    (ID_COL, Utf8, ["a", "b", "c", "d"]),
                    ("kind", Utf8, ["start", "mid", "mid", "end"])
                )
                .unwrap(),
                record_batch!(
                    (ID_COL, Utf8, ["ab", "ac", "bd", "cd", "ba"]),
                    (EDGE_SRC_COL, Utf8, ["a", "a", "b", "c", "b"]),
                    (EDGE_DEST_COL, Utf8, ["b", "c", "d", "d", "a"]),
                    ("ok", Boolean, [true, false, true, true, true])
                )
                .unwrap(),
            )
            .unwrap()
            .into(),
            data: (),
        }
    }

    fn branching_graph() -> Graph {
        Graph {
            repo: Repo::from_tables(
                record_batch!(
                    (ID_COL, Utf8, ["s", "a", "b", "c", "d", "e", "f", "z"]),
                    (
                        "kind",
                        Utf8,
                        ["start", "mid", "mid", "mid", "mid", "mid", "mid", "end"]
                    )
                )
                .unwrap(),
                record_batch!(
                    (
                        ID_COL,
                        Utf8,
                        ["sa", "sb", "sc", "ad", "ae", "bf", "cz", "dz", "ez", "fz"]
                    ),
                    (
                        EDGE_SRC_COL,
                        Utf8,
                        ["s", "s", "s", "a", "a", "b", "c", "d", "e", "f"]
                    ),
                    (
                        EDGE_DEST_COL,
                        Utf8,
                        ["a", "b", "c", "d", "e", "f", "z", "z", "z", "z"]
                    ),
                    (
                        "ok",
                        Boolean,
                        [true, true, true, true, true, true, true, true, true, true]
                    )
                )
                .unwrap(),
            )
            .unwrap()
            .into(),
            data: (),
        }
    }

    fn integer_graph() -> Graph {
        Graph {
            repo: Repo::from_tables(
                record_batch!((ID_COL, UInt64, [1, 2, 3])).unwrap(),
                record_batch!(
                    (ID_COL, UInt64, [10, 20]),
                    (EDGE_SRC_COL, UInt64, [1, 2]),
                    (EDGE_DEST_COL, UInt64, [2, 3])
                )
                .unwrap(),
            )
            .unwrap()
            .into(),
            data: (),
        }
    }

    fn parallel_star_graph(starts: u64) -> Graph {
        let target = starts;
        let nodes = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                ID_COL,
                DataType::UInt64,
                false,
            )])),
            vec![Arc::new(UInt64Array::from_iter_values(0..=target))],
        )
        .unwrap();
        let edges = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(ID_COL, DataType::UInt64, false),
                Field::new(EDGE_SRC_COL, DataType::UInt64, false),
                Field::new(EDGE_DEST_COL, DataType::UInt64, false),
            ])),
            vec![
                Arc::new(UInt64Array::from_iter_values(0..starts)),
                Arc::new(UInt64Array::from_iter_values(0..starts)),
                Arc::new(UInt64Array::from_iter_values(std::iter::repeat_n(
                    target,
                    starts as usize,
                ))),
            ],
        )
        .unwrap();
        Graph::from_arrow(nodes, edges).unwrap()
    }

    fn traversal() -> SearchOptions {
        SearchOptions {
            parallel: false,
            ..SearchOptions::new(["a"])
        }
    }

    fn path_set(result: &SearchResult<'_>) -> Vec<Vec<String>> {
        let mut paths = result
            .paths
            .iter()
            .map(|p| {
                p.nodes
                    .iter()
                    .map(|n| id_label(n.clone()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        paths.sort();
        paths
    }

    fn id_label(id: GraphId<'_>) -> String {
        match id {
            GraphId::U64(value) => value.to_string(),
            GraphId::Str(value) => value.into_owned(),
        }
    }

    fn state_u64(state: &[(String, Value)], name: &str) -> u64 {
        match state
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
        {
            Some(Value::U64(value)) => *value,
            other => panic!("expected {name} to be U64, got {other:?}"),
        }
    }

    #[test]
    fn returns_stopped_paths() {
        let graph = graph();
        let result = graph
            .search(
                DslKernel::new(
                    e::bool_lit(true),
                    [],
                    e::dest("kind").eq(e::string_lit("end")),
                    [],
                ),
                traversal(),
            )
            .unwrap();
        assert_eq!(result.paths.len(), 2);
        assert_eq!(
            result.paths[0].nodes,
            vec![
                GraphId::Str("a".into()),
                GraphId::Str("b".into()),
                GraphId::Str("d".into())
            ]
        );
        assert_eq!(
            result.paths[1].nodes,
            vec![
                GraphId::Str("a".into()),
                GraphId::Str("c".into()),
                GraphId::Str("d".into())
            ]
        );
        assert_eq!(
            result.stats,
            SearchStats {
                start_nodes: 1,
                path_entries: 5,
                evaluated_edges: 4,
                accepted_edges: 4,
                rejected_edges: 0,
                skipped_revisits: 1,
                stopped_paths: 2,
                max_depth: 2,
                materialized_node_payloads: 0,
                materialized_edge_payloads: 0,
                ..SearchStats::default()
            }
        );
    }

    #[test]
    fn filters_edges_and_limits_depth() {
        let (kernel, options) = (
            DslKernel::new(e::edge("ok"), [], e::bool_lit(true), []),
            SearchOptions {
                max_depth: Some(1),
                parallel: false,
                strategy: TraversalStrategy::DepthFirst,
                ..SearchOptions::new(["a".to_string()])
            },
        );

        let graph = graph();
        let result = graph.search(kernel, options).unwrap();
        assert_eq!(
            result
                .paths
                .iter()
                .map(|p| p.nodes.clone())
                .collect::<Vec<_>>(),
            vec![vec![GraphId::Str("a".into()), GraphId::Str("b".into())]]
        );
        assert_eq!(result.stats.evaluated_edges, 2);
        assert_eq!(result.stats.accepted_edges, 1);
        assert_eq!(result.stats.rejected_edges, 1);
        assert_eq!(result.stats.max_depth, 1);
    }

    #[test]
    fn returns_final_state_and_optional_intermediate_states() {
        let kernel = DslKernel::new(
            e::bool_lit(true),
            [("hops".into(), e::state("hops").plus(e::uint_lit(1)))],
            e::dest("kind").eq(e::string_lit("end")),
            [("hops".into(), Value::U64(0))],
        );

        let graph = graph();
        let without_history = graph
            .search(
                kernel.clone(),
                SearchOptions {
                    strategy: TraversalStrategy::BreadthFirst,
                    parallel: false,
                    ..SearchOptions::new(["a".to_string()])
                },
            )
            .unwrap();

        assert_eq!(state_u64(&without_history.paths[0].state, "hops"), 2);
        assert!(without_history.paths[0].intermediate_states.is_none());

        let with_history = graph
            .search(
                kernel,
                SearchOptions {
                    strategy: TraversalStrategy::BreadthFirst,
                    parallel: false,
                    intermediate_states: true,
                    ..SearchOptions::new(["a".to_string()])
                },
            )
            .unwrap();

        let states = with_history.paths[0].intermediate_states.as_ref().unwrap();
        assert_eq!(states.len(), with_history.paths[0].nodes.len());
        assert_eq!(
            states
                .iter()
                .map(|state| state_u64(state, "hops"))
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(states.last().unwrap(), &with_history.paths[0].state);
    }

    #[test]
    fn rejects_revisits_by_default() {
        let graph = graph();
        let result = graph
            .search(
                DslKernel::new(e::bool_lit(true), [], e::bool_lit(false), []),
                traversal(),
            )
            .unwrap();
        assert!(result.paths.is_empty());
        assert_eq!(result.stats.skipped_revisits, 1);
        assert_eq!(result.stats.stopped_paths, 0);
    }

    #[test]
    fn max_visits_counts_total_occurrences_and_rejects_zero() {
        let graph = graph();
        let (kernel, options) = (
            DslKernel::new(
                e::bool_lit(true),
                [],
                e::dest_id().eq(e::string_lit("a")),
                [],
            ),
            SearchOptions {
                max_depth: Some(2),
                max_visits_per_node: 2,
                parallel: false,
                strategy: TraversalStrategy::DepthFirst,
                ..SearchOptions::new(["a"])
            },
        );
        let result = graph.search(kernel, options).unwrap();
        assert_eq!(path_set(&result), vec![vec!["a", "b", "a"]]);

        let (kernel, invalid_options) = (
            DslKernel::new(e::bool_lit(true), [], e::bool_lit(false), []),
            SearchOptions {
                max_visits_per_node: 0,
                strategy: TraversalStrategy::DepthFirst,
                ..SearchOptions::new(["a"])
            },
        );
        assert!(
            graph
                .search(kernel, invalid_options)
                .unwrap_err()
                .to_string()
                .contains("max_visits_per_node")
        );
    }

    #[test]
    fn search_first_is_canonical_bfs() {
        let graph = branching_graph();
        let search = || {
            (
                DslKernel::new(
                    e::bool_lit(true),
                    [],
                    e::dest("kind").eq(e::string_lit("end")),
                    [],
                ),
                SearchOptions {
                    strategy: TraversalStrategy::DepthFirst,
                    parallel: true,
                    ..SearchOptions::new(["s"])
                },
            )
        };

        for _ in 0..4 {
            let (kernel, options) = search();
            let first = graph.search_first(kernel, options).unwrap().path.unwrap();
            assert_eq!(
                first.nodes,
                vec![
                    GraphId::Str("s".into()),
                    GraphId::Str("c".into()),
                    GraphId::Str("z".into())
                ]
            );
        }

        let starts = std::iter::once("c")
            .chain(["d", "e", "f"].into_iter().cycle().take(1_023))
            .collect::<Vec<_>>();
        for threads in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let first = pool
                .install(|| {
                    graph.search_first(
                        DslKernel::new(
                            e::bool_lit(true),
                            [],
                            e::dest("kind").eq(e::string_lit("end")),
                            [],
                        ),
                        SearchOptions {
                            strategy: TraversalStrategy::DepthFirst,
                            ..SearchOptions::new(starts.iter().copied())
                        },
                    )
                })
                .unwrap()
                .path
                .unwrap();
            assert_eq!(
                first.nodes,
                vec![GraphId::Str("c".into()), GraphId::Str("z".into())]
            );
        }
    }

    #[test]
    fn reports_unknown_start_node() {
        let (kernel, options) = (
            DslKernel::new(
                e::bool_lit(true),
                [],
                e::bool_lit(true),
                [("x".to_string(), Value::U64(0))],
            ),
            SearchOptions {
                strategy: TraversalStrategy::DepthFirst,
                ..SearchOptions::new(["missing".to_string()])
            },
        );

        assert!(
            graph()
                .search(kernel, options)
                .unwrap_err()
                .to_string()
                .contains("unknown start node")
        );
    }

    #[test]
    fn integer_ids_materialize_and_dsl_ids_work() {
        let graph = integer_graph();
        let result = graph
            .search(
                DslKernel::new(e::bool_lit(true), [], e::dest_id().eq(e::uint_lit(3)), []),
                SearchOptions {
                    strategy: TraversalStrategy::BreadthFirst,
                    parallel: false,
                    ..SearchOptions::new([1u64])
                },
            )
            .unwrap();

        assert_eq!(result.paths.len(), 1);
        assert_eq!(
            result.paths[0].nodes,
            vec![GraphId::U64(1), GraphId::U64(2), GraphId::U64(3)]
        );
        assert_eq!(
            result.paths[0].edges,
            vec![GraphId::U64(10), GraphId::U64(20)]
        );
    }

    #[test]
    fn string_special_id_columns_work() {
        let graph = graph();
        let result = graph
            .search(
                DslKernel::new(
                    e::edge_id().ne(e::string_lit("ac")),
                    [],
                    e::dest_id().eq(e::string_lit("d")),
                    [],
                ),
                traversal(),
            )
            .unwrap();

        assert_eq!(path_set(&result), vec![vec!["a", "b", "d"]]);
    }

    #[test]
    fn parallel_bfs_matches_serial_path_set() {
        let graph = branching_graph();
        let base = DslKernel::new(
            e::bool_lit(true),
            [],
            e::dest("kind").eq(e::string_lit("end")),
            [],
        );
        let serial = graph
            .search(
                base.clone(),
                SearchOptions {
                    strategy: TraversalStrategy::BreadthFirst,
                    parallel: false,
                    ..SearchOptions::new(["s".to_string()])
                },
            )
            .unwrap();
        let parallel = graph
            .search(
                base,
                SearchOptions {
                    strategy: TraversalStrategy::BreadthFirst,
                    parallel: true,
                    ..SearchOptions::new(["s".to_string()])
                },
            )
            .unwrap();

        assert_eq!(path_set(&parallel), path_set(&serial));
        assert_eq!(
            parallel.stats.accepted_edges + parallel.stats.rejected_edges,
            parallel.stats.evaluated_edges
        );
        assert_eq!(parallel.stats.stopped_paths, parallel.paths.len());
    }

    #[test]
    fn parallel_edge_stats_only_count_actual_rayon_work() {
        if rayon::current_num_threads() < 2 {
            return;
        }
        let starts = 512_u64;
        let graph = parallel_star_graph(starts);
        let kernel = || {
            DslKernel::new(
                e::bool_lit(true),
                [],
                e::dest_id().eq(e::uint_lit(starts)),
                [],
            )
        };
        let start_nodes = (0..starts).collect::<Vec<_>>();

        for strategy in [
            TraversalStrategy::BreadthFirst,
            TraversalStrategy::DepthFirst,
        ] {
            let serial = graph
                .search(
                    kernel(),
                    SearchOptions {
                        strategy,
                        parallel: false,
                        ..SearchOptions::new(start_nodes.clone())
                    },
                )
                .unwrap();
            let parallel = graph
                .search(
                    kernel(),
                    SearchOptions {
                        strategy,
                        parallel: true,
                        ..SearchOptions::new(start_nodes.clone())
                    },
                )
                .unwrap();

            assert_eq!(serial.stats.parallel_edges, 0);
            assert!(parallel.stats.parallel_edges > 0);
            assert_eq!(
                parallel.stats.parallel_edges,
                parallel.stats.evaluated_edges
            );
            assert_eq!(path_set(&parallel), path_set(&serial));
        }
    }

    #[test]
    fn parallel_bfs_truncates_max_paths() {
        let graph = branching_graph();
        let result = graph
            .search(
                DslKernel::new(
                    e::bool_lit(true),
                    [],
                    e::dest("kind").eq(e::string_lit("end")),
                    [],
                ),
                SearchOptions {
                    strategy: TraversalStrategy::BreadthFirst,
                    max_paths: Some(2),
                    parallel: true,
                    ..SearchOptions::new(["s".to_string()])
                },
            )
            .unwrap();

        assert_eq!(result.paths.len(), 2);
    }

    #[test]
    fn parallel_dfs_returns_valid_paths() {
        let graph = branching_graph();
        let result = graph
            .search(
                DslKernel::new(
                    e::bool_lit(true),
                    [],
                    e::dest("kind").eq(e::string_lit("end")),
                    [],
                ),
                SearchOptions {
                    strategy: TraversalStrategy::DepthFirst,
                    parallel: true,
                    ..SearchOptions::new(["s".to_string()])
                },
            )
            .unwrap();

        assert_eq!(result.paths.len(), 4);
        for path in &result.paths {
            assert_eq!(path.nodes.first(), Some(&GraphId::Str("s".into())));
            assert_eq!(path.nodes.last(), Some(&GraphId::Str("z".into())));
        }
        assert_eq!(path_set(&result).len(), 4);
    }

    /// This test case is needed because parallel DFS was highly unoptimized for 1 thread previously,
    /// and remediation required adding [`DfsSeed`] so parent links remain valid after splitting work out of a temporary arena.
    #[test]
    fn parallel_dfs_single_thread_branch_returns_valid_paths() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let graph = branching_graph();
            let parallel = graph
                .search(
                    DslKernel::new(
                        e::bool_lit(true),
                        [],
                        e::dest("kind").eq(e::string_lit("end")),
                        [],
                    ),
                    SearchOptions {
                        strategy: TraversalStrategy::DepthFirst,
                        parallel: true,
                        ..SearchOptions::new(["s".to_string()])
                    },
                )
                .unwrap();
            let serial = graph
                .search(
                    DslKernel::new(
                        e::bool_lit(true),
                        [],
                        e::dest("kind").eq(e::string_lit("end")),
                        [],
                    ),
                    SearchOptions {
                        strategy: TraversalStrategy::DepthFirst,
                        parallel: false,
                        ..SearchOptions::new(["s".to_string()])
                    },
                )
                .unwrap();

            assert_eq!(parallel.paths.len(), 4);
            assert_eq!(path_set(&parallel), path_set(&serial));
        });
    }

    #[test]
    fn parallel_dfs_soft_stop_returns_exact_max_paths() {
        let graph = branching_graph();
        let result = graph
            .search(
                DslKernel::new(
                    e::bool_lit(true),
                    [],
                    e::dest("kind").eq(e::string_lit("end")),
                    [],
                ),
                SearchOptions {
                    strategy: TraversalStrategy::DepthFirst,
                    max_paths: Some(2),
                    parallel: true,
                    ..SearchOptions::new(["s".to_string()])
                },
            )
            .unwrap();

        assert_eq!(result.paths.len(), 2);
    }
}
