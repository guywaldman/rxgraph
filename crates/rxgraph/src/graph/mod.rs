mod cache;
mod csr;
#[cfg(feature = "display")]
mod display;
#[allow(clippy::module_inception)]
mod graph;
mod reach;
mod repo;
#[cfg(feature = "algorithms")]
mod shortest_index;

#[cfg(feature = "display")]
pub use display::{Dot, Mermaid};
#[cfg(feature = "display")]
pub(crate) use display::{default_label, render_dot, render_mermaid};
pub use graph::*;
pub use reach::{ReachIndex, ReachSpec};
#[cfg(test)]
pub(crate) use repo::Repo;
#[cfg(test)]
pub(crate) use repo::{EDGE_DEST_COL, EDGE_SRC_COL, ID_COL};
pub use repo::{EdgeId, NodeId};
pub(crate) use repo::{EdgeIndex, NodeIndex};
#[cfg(feature = "algorithms")]
pub use shortest_index::ShortestPathIndex;
