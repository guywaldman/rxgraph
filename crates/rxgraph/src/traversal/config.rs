use std::time::Duration;

use crate::NodeRef;

use super::{TargetOptions, engine::RunConfig};

/// Order in which paths are expanded.
#[derive(Debug, Clone, Copy, Default)]
pub enum TraversalStrategy {
    /// Expand all paths at depth `n` before depth `n + 1`.
    #[default]
    BreadthFirst,
    /// Follow the newest accepted path first.
    DepthFirst,
}

/// Configuration shared by Rust graph searches.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    /// Graph IDs or graph-local indexes where traversal starts.
    pub start_nodes: Vec<NodeRef<'static>>,
    /// Maximum accepted-edge depth. The default is unlimited.
    pub max_depth: Option<usize>,
    /// Maximum returned path count. Parallel workers can finish in-flight work
    /// after the limit is reached.
    pub max_paths: Option<usize>,
    /// Wall-clock budget, including time between stream pulls.
    /// Expiry returns [`super::SearchTimeout`].
    pub timeout: Option<Duration>,
    /// Search order. Defaults to breadth-first.
    pub strategy: TraversalStrategy,
    /// Maximum occurrences of any node within one path. Defaults to one.
    pub max_visits_per_node: usize,
    /// Maximum non-overlapping completions of each distinct directed simple
    /// cycle within a path. `None` disables this additional limit.
    ///
    /// Cycle identity uses edge IDs, so parallel edges form different cycles;
    /// rotations of the same directed cycle are equivalent. The per-node limit
    /// also applies, so raise it when allowing cycles.
    pub max_visits_per_cycle: Option<usize>,
    /// Enable parallel traversal where supported. Enabled by default.
    pub parallel: bool,
    /// Include per-node state history in returned paths. Disabled by default.
    pub intermediate_states: bool,
    /// Report search progress on stderr. Disabled by default.
    pub progress: bool,
    /// Optional target-aware optimizations for native kernels.
    pub optimizations: Option<TargetOptions>,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            start_nodes: Vec::new(),
            max_depth: None,
            max_paths: None,
            timeout: None,
            strategy: TraversalStrategy::default(),
            max_visits_per_node: 1,
            max_visits_per_cycle: None,
            parallel: true,
            intermediate_states: false,
            progress: false,
            optimizations: None,
        }
    }
}

impl SearchOptions {
    /// Sets the starting nodes and uses default traversal options.
    pub fn new<'id>(starts: impl IntoIterator<Item = impl Into<NodeRef<'id>>>) -> Self {
        Self {
            start_nodes: starts
                .into_iter()
                .map(|id| id.into().into_owned())
                .collect(),
            ..Self::default()
        }
    }

    /// Enables target-aware native traversal with the given settings.
    pub fn with_optimizations(mut self, optimizations: TargetOptions) -> Self {
        self.optimizations = Some(optimizations);
        self
    }

    pub(super) fn first(mut self) -> Self {
        self.max_paths = Some(1);
        self.strategy = TraversalStrategy::BreadthFirst;
        self.parallel = false;
        self
    }

    pub(super) fn start(self) -> (RunConfig, Option<TargetOptions>) {
        let optimizations = self.optimizations;
        (self.into(), optimizations)
    }
}
