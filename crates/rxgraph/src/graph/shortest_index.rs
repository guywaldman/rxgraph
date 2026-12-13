//! Reusable shortest paths to one graph-local target.

use std::sync::Arc;

use super::{Graph, NodeId, NodeIndex};
use crate::GraphError;

/// A shortest-path index for a fixed target on one graph topology.
///
/// The index stores one 32-bit next hop per node. Its construction uses
/// reverse adjacency and temporary graph-sized distance and queue arrays.
pub struct ShortestPathIndex {
    identity: Arc<()>,
    target: NodeIndex,
    next: Vec<NodeIndex>,
}

impl<T> Graph<T> {
    /// Build an index for repeated unweighted shortest-path queries to `target`.
    pub fn shortest_path_index(
        &self,
        target: impl Into<NodeId>,
    ) -> Result<ShortestPathIndex, GraphError> {
        let target = target.into();
        let target = self.resolve_node(target).ok_or_else(|| {
            GraphError::message(format!("node id {target} is not present in the graph"))
        })?;
        let mut distances = vec![u32::MAX; self.node_count()];
        let mut queue = vec![target];
        distances[usize::from(target)] = 0;
        let mut head = 0;
        while let Some(&node) = queue.get(head) {
            head += 1;
            let depth = distances[usize::from(node)];
            for source in self.repo.incoming(node) {
                if distances[usize::from(source)] == u32::MAX {
                    distances[usize::from(source)] = depth + 1;
                    queue.push(source);
                }
            }
        }
        let mut next = vec![NodeIndex::MAX; self.node_count()];
        next[usize::from(target)] = target;
        for source in queue {
            let depth = distances[usize::from(source)];
            if depth == 0 {
                continue;
            }
            // The first shortest successor matches the forward BFS tie order.
            next[usize::from(source)] = self
                .repo
                .outgoing_dests(source)
                .iter()
                .copied()
                .find(|dest| distances[usize::from(*dest)] == depth - 1)
                .expect("reachable non-target node has a shortest successor");
        }
        Ok(ShortestPathIndex {
            identity: Arc::clone(&self.repo.topology_identity),
            target,
            next,
        })
    }
}

impl ShortestPathIndex {
    /// Find a path from `source` to the indexed target.
    pub fn path<T>(
        &self,
        graph: &Graph<T>,
        source: impl Into<NodeId>,
    ) -> Result<Option<Vec<NodeId>>, GraphError> {
        if !Arc::ptr_eq(&self.identity, &graph.repo.topology_identity) {
            return Err(GraphError::message(
                "shortest-path index belongs to another graph topology",
            ));
        }
        let source = source.into();
        let mut node = graph.resolve_node(source).ok_or_else(|| {
            GraphError::message(format!("node id {source} is not present in the graph"))
        })?;
        if self.next[usize::from(node)] == NodeIndex::MAX {
            return Ok(None);
        }
        let mut path = vec![node.into()];
        while node != self.target {
            node = self.next[usize::from(node)];
            path.push(node.into());
        }
        Ok(Some(path))
    }
}
