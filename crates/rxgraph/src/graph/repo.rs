use std::{
    collections::HashMap,
    convert::Infallible,
    fmt,
    sync::{Arc, OnceLock},
};

use anyhow::{Context, Result, bail};
use arrow::array::{Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, FieldRef, Schema};
#[cfg(feature = "algorithms")]
use std::sync::Mutex;

use crate::{
    arrow::validate_field_exists,
    graph::csr::{Csr, Offset, build_csr},
};

/// Graph-local node index used for traversal and storage.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct NodeIndex(pub u32);

/// Graph-local edge index used for traversal and storage.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct EdgeIndex(pub u32);

macro_rules! index_conversions {
    ($type:ident) => {
        impl From<u32> for $type {
            fn from(value: u32) -> Self {
                Self(value)
            }
        }
        impl TryFrom<usize> for $type {
            type Error = std::num::TryFromIntError;
            fn try_from(value: usize) -> Result<Self, Self::Error> {
                Ok(Self(u32::try_from(value)?))
            }
        }
        impl TryFrom<u64> for $type {
            type Error = std::num::TryFromIntError;
            fn try_from(value: u64) -> Result<Self, Self::Error> {
                Ok(Self(u32::try_from(value)?))
            }
        }
        impl PartialEq<u32> for $type {
            fn eq(&self, other: &u32) -> bool {
                self.0 == *other
            }
        }
        impl From<$type> for u32 {
            fn from(value: $type) -> Self {
                value.0
            }
        }
        impl From<$type> for usize {
            fn from(value: $type) -> Self {
                value.0 as usize
            }
        }
        impl From<$type> for u64 {
            fn from(value: $type) -> Self {
                u64::from(value.0)
            }
        }
        impl fmt::Display for $type {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}
impl NodeIndex {
    pub const MAX: Self = Self(u32::MAX);
}
index_conversions!(NodeIndex);
index_conversions!(EdgeIndex);

pub const ID_COL: &str = "id";
pub const TYPE_COL: &str = "type";

pub const EDGE_SRC_COL: &str = "src";
pub const EDGE_DEST_COL: &str = "dest";

const NODE_TOPOLOGY_COLS: &[&str] = &[ID_COL];
const EDGE_TOPOLOGY_COLS: &[&str] = &[ID_COL, EDGE_SRC_COL, EDGE_DEST_COL];

/// A graph-local node or edge position.
///
/// [`NodeId`] and [`EdgeId`] are interchangeable names for this type.
/// Unsigned integer conversions are infallible when the value always fits in
/// `usize`; use `TryFrom` when it may not fit.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Id(pub usize);

pub use self::Id as EdgeId;
pub use self::Id as NodeId;

impl From<Id> for usize {
    fn from(value: Id) -> Self {
        value.0
    }
}
impl From<usize> for Id {
    fn from(value: usize) -> Self {
        Self(value)
    }
}
impl From<u8> for Id {
    fn from(value: u8) -> Self {
        Self(usize::from(value))
    }
}
impl From<u16> for Id {
    fn from(value: u16) -> Self {
        Self(usize::from(value))
    }
}
#[cfg(any(target_pointer_width = "32", target_pointer_width = "64"))]
impl From<u32> for Id {
    fn from(value: u32) -> Self {
        Self(value as usize)
    }
}
#[cfg(target_pointer_width = "16")]
impl TryFrom<u32> for Id {
    type Error = std::num::TryFromIntError;
    fn try_from(value: u32) -> Result<Self, Self::Error> {
        usize::try_from(value).map(Self)
    }
}
#[cfg(target_pointer_width = "64")]
impl From<u64> for Id {
    fn from(value: u64) -> Self {
        Self(value as usize)
    }
}
#[cfg(not(target_pointer_width = "64"))]
impl TryFrom<u64> for Id {
    type Error = std::num::TryFromIntError;
    fn try_from(value: u64) -> Result<Self, Self::Error> {
        usize::try_from(value).map(Self)
    }
}
impl TryFrom<u128> for Id {
    type Error = std::num::TryFromIntError;
    fn try_from(value: u128) -> Result<Self, Self::Error> {
        usize::try_from(value).map(Self)
    }
}
impl fmt::Display for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<NodeIndex> for Id {
    fn from(value: NodeIndex) -> Self {
        Self(usize::from(value))
    }
}
impl From<EdgeIndex> for Id {
    fn from(value: EdgeIndex) -> Self {
        Self(usize::from(value))
    }
}

#[derive(Debug)]
pub(crate) struct Repo {
    /// Stable identity of this topology, even if the Graph value is moved.
    pub(crate) topology_identity: Arc<()>,
    pub(crate) derived_cache: super::cache::DerivedCache,
    // Reuse shortest-path buffers while this topology is alive.
    #[cfg(feature = "algorithms")]
    pub(super) shortest_scratch:
        OnceLock<Box<[super::graph::ShortestPool; super::graph::SHORTEST_SHARDS]>>,
    csr_offsets: Vec<Offset>,
    csr_dests: Vec<NodeIndex>,
    edge_ids: Vec<EdgeIndex>,
    pending_edges: Vec<(NodeIndex, NodeIndex)>,
    pending_rows: HashMap<NodeIndex, PendingRow>,
    pending_sources: Vec<u64>,
    pending_csr: OnceLock<Csr>,
    node_count: usize,
    edge_count: usize,

    nodes: RecordBatch,
    edges: RecordBatch,

    /// Reverse adjacency, built lazily from the forward CSR.
    incoming: OnceLock<IncomingCsr>,

    /// Bounded cache for repeated direct-edge queries from a high-degree node.
    #[cfg(feature = "algorithms")]
    hub: Mutex<Option<HubIndex>>,

    /// Degree vectors, only used when whole-graph degree query and cached after.
    /// Search-only workloads never touch these, so construction stays cheap;
    /// degree-heavy workloads pay the O(n) build once instead of on every call.
    out_degrees: OnceLock<Vec<usize>>,
    in_degrees: OnceLock<Vec<usize>>,
    degrees: OnceLock<Vec<usize>>,
}

#[cfg(feature = "algorithms")]
#[derive(Debug)]
struct HubIndex {
    source: NodeIndex,
    queries: u8,
    destinations: Option<Vec<u64>>,
}

#[derive(Debug, Default)]
struct PendingRow {
    edges: Vec<EdgeIndex>,
    dests: Vec<NodeIndex>,
    merged: OnceLock<(Vec<EdgeIndex>, Vec<NodeIndex>)>,
}

#[derive(Debug)]
struct IncomingCsr {
    offsets: Vec<Offset>,
    srcs: Vec<NodeIndex>,
    edge_ids: OnceLock<Vec<EdgeIndex>>,
}

impl Repo {
    #[cfg(feature = "algorithms")]
    pub(crate) fn has_uncompacted_rows(&self) -> bool {
        (!self.pending_edges.is_empty() || self.csr_offsets.len() != self.node_count + 1)
            && self.pending_csr.get().is_none()
    }

    #[cfg(feature = "algorithms")]
    pub(crate) fn incremental_topology(&self) -> Option<(&[Offset], &[NodeIndex], &[u64])> {
        self.has_uncompacted_rows().then_some((
            &self.csr_offsets,
            &self.csr_dests,
            &self.pending_sources,
        ))
    }
    pub(crate) fn topology(&self) -> (&[Offset], &[NodeIndex]) {
        if self.pending_edges.is_empty() && self.csr_offsets.len() == self.node_count + 1 {
            (&self.csr_offsets, &self.csr_dests)
        } else {
            let (offsets, _, destinations) = self.csr();
            (offsets, destinations)
        }
    }

    fn csr(&self) -> (&[Offset], &[EdgeIndex], &[NodeIndex]) {
        if self.pending_edges.is_empty() && self.csr_offsets.len() == self.node_count + 1 {
            return (&self.csr_offsets, &self.edge_ids, &self.csr_dests);
        }
        let csr = match self.pending_csr.get() {
            Some(csr) => csr,
            None => {
                // Keep slow work outside OnceLock so timed searches do not
                // wait on another thread's initialization.
                let built = self.build_pending_csr(|_| Ok::<_, Infallible>(())).unwrap();
                self.pending_csr.get_or_init(|| built)
            }
        };
        (&csr.offsets, &csr.edge_ids, &csr.dests)
    }

    // Only publish a complete CSR. A timed-out build can be retried later.
    pub(crate) fn try_prepare_csr(&self, check: impl Fn(usize) -> Result<()>) -> Result<()> {
        if (self.pending_edges.is_empty() && self.csr_offsets.len() == self.node_count + 1)
            || self.pending_csr.get().is_some()
        {
            return Ok(());
        }
        check(0)?;
        let csr = self.build_pending_csr(check)?;
        let _ = self.pending_csr.set(csr);
        Ok(())
    }

    fn build_pending_csr<E>(
        &self,
        check: impl Fn(usize) -> std::result::Result<(), E>,
    ) -> std::result::Result<Csr, E> {
        fn filled<T: Clone, E>(
            len: usize,
            value: T,
            check: &impl Fn(usize) -> std::result::Result<(), E>,
        ) -> std::result::Result<Vec<T>, E> {
            let mut result = Vec::with_capacity(len);
            while result.len() < len {
                check(0)?;
                result.resize((result.len() + 4096).min(len), value.clone());
            }
            Ok(result)
        }
        let mut offsets = filled(self.node_count + 1, 0, &check)?;
        for source in 0..self.csr_offsets.len() - 1 {
            check(source)?;
            offsets[source + 1] = self.csr_offsets[source + 1] - self.csr_offsets[source];
        }
        for (index, &(source, _)) in self.pending_edges.iter().enumerate() {
            check(index)?;
            offsets[usize::from(source) + 1] += 1;
        }
        for source in 0..self.node_count {
            check(source)?;
            offsets[source + 1] += offsets[source];
        }
        let mut dests = filled(self.edge_count, NodeIndex(0), &check)?;
        let mut edge_ids = filled(self.edge_count, EdgeIndex(0), &check)?;
        let mut cursor = filled(offsets.len(), 0, &check)?;
        for (index, chunk) in offsets.chunks(4096).enumerate() {
            check(0)?;
            let start = index * 4096;
            cursor[start..start + chunk.len()].copy_from_slice(chunk);
        }
        for source in 0..self.csr_offsets.len() - 1 {
            check(source)?;
            let from = self.csr_offsets[source] as usize;
            let end = self.csr_offsets[source + 1] as usize;
            let to = offsets[source] as usize;
            for (index, chunk) in self.csr_dests[from..end].chunks(4096).enumerate() {
                check(0)?;
                let start = index * 4096;
                dests[to + start..to + start + chunk.len()].copy_from_slice(chunk);
                edge_ids[to + start..to + start + chunk.len()]
                    .copy_from_slice(&self.edge_ids[from + start..from + start + chunk.len()]);
            }
            cursor[source] += (end - from) as u32;
        }
        for (index, &(source, dest)) in self.pending_edges.iter().enumerate() {
            check(index)?;
            let source = usize::from(source);
            let pos = cursor[source] as usize;
            dests[pos] = dest;
            edge_ids[pos] = EdgeIndex((self.csr_dests.len() + index) as u32);
            cursor[source] += 1;
        }
        check(0)?;
        Ok(Csr {
            offsets,
            dests,
            edge_ids,
        })
    }

    pub(crate) fn append_topology(
        &mut self,
        node_count: usize,
        edges: &[(NodeId, NodeId)],
    ) -> Result<()> {
        if node_count > u32::MAX as usize
            || self
                .edge_count
                .checked_add(edges.len())
                .is_none_or(|n| n > u32::MAX as usize)
        {
            bail!("too many nodes or edges");
        }
        for &(source, dest) in edges {
            if source.0 >= node_count || dest.0 >= node_count {
                bail!("edge references missing node");
            }
        }
        let nodes = empty_payload(node_count)?;
        let edge_count = self.edge_count + edges.len();
        let edge_payloads = empty_payload(edge_count)?;
        // Adopt an already materialized CSR before extending it again.
        let compact = self.pending_edges.len() >= 65_536usize.max(self.csr_dests.len() / 2);
        let csr = self.pending_csr.take().or_else(|| {
            compact.then(|| self.build_pending_csr(|_| Ok::<_, Infallible>(())).unwrap())
        });
        if let Some(csr) = csr {
            self.csr_offsets = csr.offsets;
            self.csr_dests = csr.dests;
            self.edge_ids = csr.edge_ids;
            self.pending_edges.clear();
            self.pending_rows.clear();
            self.pending_sources.clear();
        }
        let first_edge = self.edge_count;
        self.node_count = node_count;
        self.edge_count = edge_count;
        self.pending_edges.extend(
            edges
                .iter()
                .map(|(src, dst)| (NodeIndex(src.0 as u32), NodeIndex(dst.0 as u32))),
        );
        if !edges.is_empty() {
            self.pending_sources.resize(node_count.div_ceil(64), 0);
        }
        for (index, &(src, dest)) in edges.iter().enumerate() {
            self.pending_sources[src.0 / 64] |= 1 << (src.0 % 64);
            let row = self
                .pending_rows
                .entry(NodeIndex(src.0 as u32))
                .or_default();
            row.edges.push(EdgeIndex((first_edge + index) as u32));
            row.dests.push(NodeIndex(dest.0 as u32));
            row.merged.take();
        }
        self.nodes = nodes;
        self.edges = edge_payloads;
        self.topology_identity = Arc::new(());
        self.derived_cache = super::cache::DerivedCache::default();
        self.incoming = OnceLock::new();
        #[cfg(feature = "algorithms")]
        {
            self.hub = std::sync::Mutex::new(None);
        }
        self.out_degrees = OnceLock::new();
        self.in_degrees = OnceLock::new();
        self.degrees = OnceLock::new();
        Ok(())
    }

    #[cfg(feature = "algorithms")]
    pub(crate) fn contains_direct_edge(
        &self,
        source: NodeIndex,
        target: NodeIndex,
        neighbors: &[NodeIndex],
    ) -> bool {
        if neighbors.len() < 4096 {
            return neighbors.contains(&target);
        }
        let mut cache = self.hub.lock().unwrap_or_else(|error| error.into_inner());
        let entry = cache.get_or_insert_with(|| HubIndex {
            source,
            queries: 0,
            destinations: None,
        });
        if entry.source != source {
            *entry = HubIndex {
                source,
                queries: 0,
                destinations: None,
            };
        }
        entry.queries = entry.queries.saturating_add(1);
        if entry.queries >= 8 && entry.destinations.is_none() {
            let mut bits = vec![0u64; self.node_count.div_ceil(64)];
            for &destination in neighbors {
                let index = usize::from(destination);
                bits[index / 64] |= 1u64 << (index % 64);
            }
            entry.destinations = Some(bits);
        }
        if let Some(bits) = &entry.destinations {
            let index = usize::from(target);
            bits[index / 64] & (1u64 << (index % 64)) != 0
        } else {
            drop(cache);
            neighbors.contains(&target)
        }
    }
    #[cfg(any(feature = "python", all(test, feature = "algorithms")))]
    pub(crate) fn is_contiguous_u64(&self) -> bool {
        true
    }
    #[cfg(any(feature = "python", all(test, feature = "algorithms")))]
    pub(crate) fn has_u64_ids(&self) -> bool {
        true
    }
    pub(crate) fn internal_edge(&self, id: EdgeId) -> Option<EdgeIndex> {
        (id.0 < self.edge_count).then_some(EdgeIndex(id.0 as u32))
    }
    #[cfg(feature = "algorithms")]
    pub(crate) fn external_nodes(&self, nodes: Vec<NodeIndex>) -> Vec<NodeId> {
        nodes
            .into_iter()
            .map(|node| NodeId(usize::from(node)))
            .collect()
    }

    pub(crate) fn node_count(&self) -> usize {
        self.node_count
    }

    pub(crate) fn edge_count(&self) -> usize {
        self.edge_count
    }

    /// Node payload batch (topology columns stripped). Row index equals internal node ID.
    pub(crate) fn node_batch(&self) -> &RecordBatch {
        &self.nodes
    }

    /// Edge payload batch (topology columns stripped). Row index equals internal edge ID.
    pub(crate) fn edge_batch(&self) -> &RecordBatch {
        &self.edges
    }

    #[cfg(any(feature = "python", all(test, feature = "algorithms")))]
    pub(crate) fn internal_node_u64(&self, external: u64) -> Option<NodeIndex> {
        (external < self.node_count as u64).then_some(NodeIndex(external as u32))
    }

    #[cfg(any(feature = "python", all(test, feature = "algorithms")))]
    pub(crate) fn external_node_u64(&self, internal: NodeIndex) -> Option<u64> {
        (usize::from(internal) < self.node_count).then_some(u64::from(internal))
    }
}

impl Repo {
    pub(crate) fn outgoing(&self, node: NodeIndex) -> impl Iterator<Item = (EdgeIndex, NodeIndex)> {
        let (edges, dests) = self.outgoing_slice(node);
        edges.iter().copied().zip(dests.iter().copied())
    }

    pub(crate) fn outgoing_slice(&self, node: NodeIndex) -> (&[EdgeIndex], &[NodeIndex]) {
        let i = usize::from(node);
        if self.pending_edges.is_empty() {
            let (start, end) = if i + 1 < self.csr_offsets.len() {
                (
                    self.csr_offsets[i] as usize,
                    self.csr_offsets[i + 1] as usize,
                )
            } else {
                (0, 0)
            };
            return (&self.edge_ids[start..end], &self.csr_dests[start..end]);
        }
        if let Some(csr) = self.pending_csr.get() {
            let start = csr.offsets[i] as usize;
            let end = csr.offsets[i + 1] as usize;
            return (&csr.edge_ids[start..end], &csr.dests[start..end]);
        }
        let (start, end) = if i + 1 < self.csr_offsets.len() {
            (
                self.csr_offsets[i] as usize,
                self.csr_offsets[i + 1] as usize,
            )
        } else {
            (0, 0)
        };
        if self
            .pending_sources
            .get(i / 64)
            .is_none_or(|bits| bits & (1 << (i % 64)) == 0)
        {
            return (&self.edge_ids[start..end], &self.csr_dests[start..end]);
        }
        let Some(row) = self.pending_rows.get(&node) else {
            return (&self.edge_ids[start..end], &self.csr_dests[start..end]);
        };
        let (edges, dests) = row.merged.get_or_init(|| {
            let mut edges = Vec::with_capacity(end - start + row.edges.len());
            edges.extend_from_slice(&self.edge_ids[start..end]);
            edges.extend_from_slice(&row.edges);
            let mut dests = Vec::with_capacity(end - start + row.dests.len());
            dests.extend_from_slice(&self.csr_dests[start..end]);
            dests.extend_from_slice(&row.dests);
            (edges, dests)
        });
        (edges, dests)
    }

    #[cfg(feature = "algorithms")]
    pub(crate) fn outgoing_dests(&self, node: NodeIndex) -> &[NodeIndex] {
        if self.pending_edges.is_empty() && self.csr_offsets.len() == self.node_count + 1 {
            let i = usize::from(node);
            return &self.csr_dests[self.csr_offsets[i] as usize..self.csr_offsets[i + 1] as usize];
        }
        self.outgoing_slice(node).1
    }

    pub(crate) fn visit_outgoing_range<E>(
        &self,
        node: NodeIndex,
        start: usize,
        end: usize,
        mut visit: impl FnMut(EdgeIndex, NodeIndex) -> std::result::Result<bool, E>,
    ) -> std::result::Result<(), E> {
        let (edges, dests) = self.outgoing_slice(node);
        for (&edge, &dest) in edges[start..end].iter().zip(&dests[start..end]) {
            if !visit(edge, dest)? {
                break;
            }
        }
        Ok(())
    }

    pub(crate) fn incoming(&self, node: NodeIndex) -> impl Iterator<Item = NodeIndex> {
        let incoming = self.incoming_csr();
        let i = usize::from(node);
        let start = incoming.offsets[i] as usize;
        let end = incoming.offsets[i + 1] as usize;
        incoming.srcs[start..end].iter().copied()
    }

    pub(crate) fn internal_node(&self, external: NodeId) -> Option<NodeIndex> {
        (external.0 < self.node_count).then_some(NodeIndex(external.0 as u32))
    }

    pub(crate) fn external_node(&self, internal: NodeIndex) -> Option<NodeId> {
        (usize::from(internal) < self.node_count).then_some(NodeId(usize::from(internal)))
    }

    pub(crate) fn external_edge(&self, internal: EdgeIndex) -> Option<EdgeId> {
        (usize::from(internal) < self.edge_count).then_some(EdgeId(usize::from(internal)))
    }

    pub(crate) fn out_degree(&self, node: NodeIndex) -> usize {
        let i = usize::from(node);
        if self.pending_edges.is_empty() {
            return if i + 1 < self.csr_offsets.len() {
                (self.csr_offsets[i + 1] - self.csr_offsets[i]) as usize
            } else {
                0
            };
        }
        if let Some(csr) = self.pending_csr.get() {
            return (csr.offsets[i + 1] - csr.offsets[i]) as usize;
        }
        let base = if i + 1 < self.csr_offsets.len() {
            (self.csr_offsets[i + 1] - self.csr_offsets[i]) as usize
        } else {
            0
        };
        base + self
            .pending_rows
            .get(&node)
            .map_or(0, |row| row.edges.len())
    }
}

impl Repo {
    pub(crate) fn incoming_edges(
        &self,
        node: NodeIndex,
    ) -> impl Iterator<Item = (EdgeIndex, NodeIndex)> {
        let incoming = self.incoming_csr();
        let edge_ids = incoming.edge_ids.get_or_init(|| {
            let mut result = vec![EdgeIndex(0); self.edge_count];
            let mut cursor = incoming.offsets.clone();
            let (offsets, ids, dests) = self.csr();
            for src in 0..self.node_count {
                let start = offsets[src] as usize;
                let end = offsets[src + 1] as usize;
                for index in start..end {
                    let dest = usize::from(dests[index]);
                    let pos = cursor[dest] as usize;
                    result[pos] = ids[index];
                    cursor[dest] += 1;
                }
            }
            result
        });
        let i = usize::from(node);
        let start = incoming.offsets[i] as usize;
        let end = incoming.offsets[i + 1] as usize;
        edge_ids[start..end]
            .iter()
            .copied()
            .zip(incoming.srcs[start..end].iter().copied())
    }

    /// Returns the reverse-adjacency CSR, building it on first use.
    fn incoming_csr(&self) -> &IncomingCsr {
        self.incoming
            .get_or_init(|| self.build_incoming(|_| Ok::<_, Infallible>(())).unwrap())
    }

    /// Publish the reverse index only after a cancellable build finishes.
    pub(crate) fn try_prepare_incoming(&self, check: impl Fn(usize) -> Result<()>) -> Result<()> {
        self.try_prepare_csr(&check)?;
        if self.incoming.get().is_none() {
            let incoming = self.build_incoming(check)?;
            self.incoming.get_or_init(|| incoming);
        }
        Ok(())
    }

    fn build_incoming<E>(&self, check: impl Fn(usize) -> Result<(), E>) -> Result<IncomingCsr, E> {
        let (forward_offsets, dests) = self.topology();
        let mut offsets = vec![0 as Offset; self.node_count + 1];
        for (index, &dest) in dests.iter().enumerate() {
            check(index)?;
            offsets[usize::from(dest) + 1] += 1;
        }
        for i in 1..offsets.len() {
            check(i)?;
            offsets[i] += offsets[i - 1];
        }

        let mut srcs = vec![NodeIndex(0); dests.len()];
        let mut cursor = offsets.clone();
        for src in 0..self.node_count {
            check(src)?;
            let start = forward_offsets[src] as usize;
            let end = forward_offsets[src + 1] as usize;
            for (offset, &dest) in dests[start..end].iter().enumerate() {
                check(start + offset + 1)?;
                let dest = usize::from(dest);
                let pos = cursor[dest] as usize;
                srcs[pos] = NodeIndex(src as u32);
                cursor[dest] += 1;
            }
        }
        Ok(IncomingCsr {
            offsets,
            srcs,
            edge_ids: OnceLock::new(),
        })
    }

    pub(crate) fn out_degrees(&self) -> Vec<usize> {
        self.out_degrees
            .get_or_init(|| degrees_from_offsets(self.topology().0))
            .clone()
    }

    pub(crate) fn in_degrees(&self) -> Vec<usize> {
        self.in_degrees
            .get_or_init(|| degrees_from_offsets(&self.incoming_csr().offsets))
            .clone()
    }

    pub(crate) fn degrees(&self) -> Vec<usize> {
        self.degrees.get_or_init(|| self.compute_degrees()).clone()
    }

    fn compute_degrees(&self) -> Vec<usize> {
        let out = self.topology().0;
        let incoming = &self.incoming_csr().offsets;
        (0..self.node_count)
            .map(|i| {
                let out_deg = (out[i + 1] - out[i]) as usize;
                let in_deg = (incoming[i + 1] - incoming[i]) as usize;
                out_deg + in_deg
            })
            .collect()
    }
}

impl Repo {
    pub(crate) fn from_tables(nodes: RecordBatch, edges: RecordBatch) -> Result<Self> {
        Self::from_tables_with_options(nodes, edges, crate::BuildOptions::default())
    }

    pub(crate) fn from_tables_with_options(
        nodes: RecordBatch,
        edges: RecordBatch,
        options: crate::BuildOptions,
    ) -> Result<Self> {
        let topology = preprocess_graph(&nodes, &edges, options)?;
        Self::from_topology(
            topology,
            strip_topology_columns(nodes, NODE_TOPOLOGY_COLS)?,
            strip_topology_columns(edges, EDGE_TOPOLOGY_COLS)?,
        )
    }

    pub(crate) fn from_edges<I: Into<NodeId>>(
        nodes: impl IntoIterator<Item = I>,
        edges: impl IntoIterator<Item = (I, I, I)>,
        options: crate::BuildOptions,
    ) -> Result<Self> {
        let topology = collect_u64(
            nodes.into_iter().map(|id| Ok(id.into().0 as u64)),
            edges.into_iter().map(|(id, src, dest)| {
                Ok((
                    id.into().0 as u64,
                    src.into().0 as u64,
                    dest.into().0 as u64,
                ))
            }),
            options,
        )?;
        let node_count = topology.node_count;
        let edge_count = topology
            .grouped_csr
            .as_ref()
            .map_or(topology.edge_endpoints.len(), |csr| csr.dests.len());
        Self::from_topology(
            topology,
            empty_payload(node_count)?,
            empty_payload(edge_count)?,
        )
    }

    fn from_topology(
        Preprocessed {
            node_count: _,
            edge_endpoints,
            grouped_csr,
        }: Preprocessed,
        nodes: RecordBatch,
        edges: RecordBatch,
    ) -> Result<Self> {
        let node_count = nodes.num_rows();
        let csr = match grouped_csr {
            Some(csr) => csr,
            None => build_csr(node_count, &edge_endpoints).context("failed to construct CSR")?,
        };
        let edge_count = csr.dests.len();
        let Csr {
            offsets: csr_offsets,
            edge_ids,
            dests: csr_dests,
        } = csr;

        Ok(Self {
            topology_identity: Arc::new(()),
            derived_cache: super::cache::DerivedCache::default(),
            #[cfg(feature = "algorithms")]
            shortest_scratch: OnceLock::new(),
            nodes,
            edges,
            node_count,
            edge_count,
            csr_offsets,
            csr_dests,
            edge_ids,
            pending_edges: Vec::new(),
            pending_rows: HashMap::new(),
            pending_sources: Vec::new(),
            pending_csr: OnceLock::new(),
            incoming: OnceLock::new(),
            #[cfg(feature = "algorithms")]
            hub: Mutex::new(None),
            out_degrees: OnceLock::new(),
            in_degrees: OnceLock::new(),
            degrees: OnceLock::new(),
        })
    }
}

fn empty_payload(row_count: usize) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new_with_options(
        Arc::new(Schema::empty()),
        vec![],
        &arrow::record_batch::RecordBatchOptions::new().with_row_count(Some(row_count)),
    )?)
}

fn strip_topology_columns(batch: RecordBatch, topology_cols: &[&str]) -> Result<RecordBatch> {
    let row_count = batch.num_rows();
    let mut fields = Vec::<FieldRef>::with_capacity(batch.num_columns());
    let mut columns = Vec::with_capacity(batch.num_columns());

    for (index, field) in batch.schema().fields().iter().enumerate() {
        if topology_cols.contains(&field.name().as_str()) {
            continue;
        }
        fields.push(field.clone());
        columns.push(batch.column(index).clone());
    }

    RecordBatch::try_new_with_options(
        Schema::new(fields).into(),
        columns,
        &arrow::record_batch::RecordBatchOptions::new().with_row_count(Some(row_count)),
    )
    .context("failed to build payload table")
}

fn degrees_from_offsets(offsets: &[Offset]) -> Vec<usize> {
    offsets
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) as usize)
        .collect()
}

struct Preprocessed {
    node_count: usize,
    edge_endpoints: Vec<(NodeIndex, NodeIndex)>,
    grouped_csr: Option<Csr>,
}

fn preprocess_graph(
    nodes: &RecordBatch,
    edges: &RecordBatch,
    options: crate::BuildOptions,
) -> Result<Preprocessed> {
    validate_type_col(nodes, "nodes")?;
    validate_type_col(edges, "edges")?;

    let mode = id_mode(nodes, ID_COL).context("validation failed for nodes table")?;
    require_mode(edges, ID_COL, mode).context("validation failed for edges table")?;
    require_mode(edges, EDGE_SRC_COL, mode).context("validation failed for edges table")?;
    require_mode(edges, EDGE_DEST_COL, mode).context("validation failed for edges table")?;

    match mode {
        IdMode::U64 => preprocess_u64(nodes, edges, options),
        IdMode::Str => bail!("graph IDs must be graph-local unsigned indexes"),
    }
}

fn preprocess_u64(
    nodes: &RecordBatch,
    edges: &RecordBatch,
    options: crate::BuildOptions,
) -> Result<Preprocessed> {
    let node_ids = u64_col(nodes, ID_COL)?;
    let edge_ids = u64_col(edges, ID_COL)?;
    let edge_srcs = u64_col(edges, EDGE_SRC_COL)?;
    let edge_dests = u64_col(edges, EDGE_DEST_COL)?;

    let required = |array: &UInt64Array, row, table, col| {
        (!array.is_null(row))
            .then(|| array.value(row))
            .with_context(|| format!("{table} row {row} has null {col}"))
    };
    collect_u64(
        (0..nodes.num_rows()).map(|row| required(node_ids, row, "nodes", ID_COL)),
        (0..edges.num_rows()).map(|row| {
            Ok((
                required(edge_ids, row, "edges", ID_COL)?,
                required(edge_srcs, row, "edges", EDGE_SRC_COL)?,
                required(edge_dests, row, "edges", EDGE_DEST_COL)?,
            ))
        }),
        options,
    )
}

fn collect_u64(
    nodes: impl Iterator<Item = Result<u64>>,
    edges: impl Iterator<Item = Result<(u64, u64, u64)>>,
    options: crate::BuildOptions,
) -> Result<Preprocessed> {
    let edge_capacity = edges.size_hint().0;
    let mut node_count = 0usize;
    for (row, id) in nodes.enumerate() {
        let id = id?;
        checked_id(row, "node")?;
        if id != row as u64 {
            bail!("node ID must equal row index {row}, got {id}");
        }
        node_count += 1;
    }
    let mut edge_count = 0usize;
    let mut edge_endpoints: Option<Vec<(NodeIndex, NodeIndex)>> = None;
    let mut offsets = vec![0_u32; node_count + 1];
    let mut dests = Vec::with_capacity(edge_capacity);
    let mut last_source = NodeIndex(0);
    for (row, edge) in edges.enumerate() {
        let (id, src_external, dest_external) = edge?;
        if id != row as u64 {
            bail!("edge ID must equal row index {row}, got {id}");
        }
        if src_external >= node_count as u64 {
            bail!("edge row {row} references missing src {src_external}");
        }
        if dest_external >= node_count as u64 {
            bail!("edge row {row} references missing dest {dest_external}");
        }
        let src = NodeIndex(src_external as u32);
        let dest = NodeIndex(dest_external as u32);
        checked_id(row, "edge")?;
        if edge_count >= u32::MAX as usize {
            bail!("too many edges for u32 CSR offsets");
        }
        if edge_endpoints.is_none() && edge_count > 0 && src < last_source {
            if dests.len() < edge_capacity / 2 {
                dests.shrink_to_fit();
            }
            edge_endpoints = Some(Vec::with_capacity(edge_capacity.saturating_sub(edge_count)));
        }
        if let Some(endpoints) = &mut edge_endpoints {
            endpoints.push((src, dest));
        } else {
            offsets[usize::from(src) + 1] += 1;
            dests.push(dest);
            last_source = src;
        }
        edge_count += 1;
    }

    let (edge_endpoints, grouped_csr) = match edge_endpoints {
        Some(endpoints) => {
            let grouped_counts = offsets.clone();
            // Group shuffled edges by source range so the counting and scatter
            // passes operate on a smaller, cache-resident portion of the CSR.
            let bucket_count = 256usize.min(node_count.max(1));
            let bucket_width = node_count.div_ceil(bucket_count).max(1);
            // A dominant source is already cache-local and bucketing it adds work.
            let sample = &endpoints[..endpoints.len().min(256)];
            let skewed = options.low_memory
                || sample.iter().take(8).any(|&(candidate, _)| {
                    sample
                        .iter()
                        .filter(|&&(source, _)| source == candidate)
                        .count()
                        * 8
                        > sample.len()
                });
            let mut bucket_sizes = vec![0usize; bucket_count];
            if !skewed {
                for &(src, _) in &endpoints {
                    bucket_sizes[usize::from(src) / bucket_width] += 1;
                }
            }
            let mut buckets: Vec<Vec<(NodeIndex, NodeIndex, EdgeIndex)>> =
                bucket_sizes.into_iter().map(Vec::with_capacity).collect();
            let grouped_len = dests.len();
            if skewed {
                for &(src, _) in &endpoints {
                    offsets[usize::from(src) + 1] += 1;
                }
            } else {
                for (index, &(src, dest)) in endpoints.iter().enumerate() {
                    let bucket = usize::from(src) / bucket_width;
                    buckets[bucket].push((src, dest, EdgeIndex((grouped_len + index) as u32)));
                }
                for bucket in &buckets {
                    for &(src, _, _) in bucket {
                        offsets[usize::from(src) + 1] += 1;
                    }
                }
            }
            for index in 1..offsets.len() {
                offsets[index] += offsets[index - 1];
            }
            let mut cursor = offsets.clone();
            let mut merged_dests = vec![NodeIndex(0); edge_count];
            let mut edge_ids = vec![EdgeIndex(0); edge_count];
            let mut original = 0usize;
            for (source, &count) in grouped_counts.iter().skip(1).enumerate() {
                for _ in 0..count {
                    let pos = cursor[source] as usize;
                    merged_dests[pos] = dests[original];
                    edge_ids[pos] = EdgeIndex(original as u32);
                    cursor[source] += 1;
                    original += 1;
                }
            }
            if skewed {
                for (index, (source, dest)) in endpoints.into_iter().enumerate() {
                    let source = usize::from(source);
                    let pos = cursor[source] as usize;
                    merged_dests[pos] = dest;
                    edge_ids[pos] = EdgeIndex((grouped_len + index) as u32);
                    cursor[source] += 1;
                }
            } else {
                drop(endpoints);
                for (source, dest, edge_id) in buckets.into_iter().flatten() {
                    let source = usize::from(source);
                    let pos = cursor[source] as usize;
                    merged_dests[pos] = dest;
                    edge_ids[pos] = edge_id;
                    cursor[source] += 1;
                }
            }
            (
                Vec::new(),
                Some(Csr {
                    offsets,
                    edge_ids,
                    dests: merged_dests,
                }),
            )
        }
        None => {
            for index in 1..offsets.len() {
                offsets[index] += offsets[index - 1];
            }
            let edge_ids = (0..edge_count)
                .map(|index| EdgeIndex(index as u32))
                .collect();
            (
                Vec::new(),
                Some(Csr {
                    offsets,
                    edge_ids,
                    dests,
                }),
            )
        }
    };
    Ok(Preprocessed {
        node_count,
        edge_endpoints,
        grouped_csr,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdMode {
    U64,
    Str,
}

fn id_mode(batch: &RecordBatch, col: &str) -> Result<IdMode> {
    let ty = validate_field_exists(batch, col)?;
    match ty {
        DataType::UInt64 => Ok(IdMode::U64),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(IdMode::Str),
        other => bail!("'{col}' must be UInt64 or string (actual type: {other})"),
    }
}

fn require_mode(batch: &RecordBatch, col: &str, mode: IdMode) -> Result<()> {
    let actual = id_mode(batch, col)?;
    if actual != mode {
        bail!("'{col}' must use the same ID type as nodes.id");
    }
    Ok(())
}

fn validate_type_col(batch: &RecordBatch, label: &str) -> Result<()> {
    if let Ok(ty) = validate_field_exists(batch, TYPE_COL)
        && !ty.is_string()
    {
        bail!("validation failed for {label} table: '{TYPE_COL}' must be a string when present");
    }
    Ok(())
}

fn u64_col<'a>(batch: &'a RecordBatch, col: &str) -> Result<&'a UInt64Array> {
    batch
        .column_by_name(col)
        .with_context(|| format!("missing '{col}' column"))?
        .as_any()
        .downcast_ref::<UInt64Array>()
        .with_context(|| format!("'{col}' must be UInt64"))
}

fn checked_id(index: usize, kind: &str) -> Result<u32> {
    let id =
        u32::try_from(index).with_context(|| format!("too many {kind}s for u32 internal IDs"))?;
    if id == u32::MAX {
        bail!("too many {kind}s for u32 internal IDs");
    }
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::record_batch;

    fn outgoing_for(repo: &Repo, external_id: NodeId) -> Vec<NodeId> {
        let internal_id = repo.internal_node(external_id).unwrap();
        repo.outgoing(internal_id)
            .map(|(_, node)| repo.external_node(node).unwrap())
            .collect()
    }

    #[cfg(feature = "algorithms")]
    #[test]
    fn ordinary_searches_use_delta_rows_until_dfs_compacts() -> Result<()> {
        let mut graph =
            crate::Graph::from_parts([(), (), (), ()], [(0usize, 1usize, ()), (1, 2, ())])?;
        graph.add_edge(NodeId(0), NodeId(3), ())?;
        assert_eq!(
            graph.bfs(NodeId(0), None)?,
            [NodeId(0), NodeId(1), NodeId(3), NodeId(2)]
        );
        assert!(graph.repo.pending_csr.get().is_none());
        assert_eq!(
            graph.shortest_path(NodeId(0), NodeId(3))?,
            Some(vec![NodeId(0), NodeId(3)])
        );
        let result = graph.search_with(
            0usize,
            |cx| -> Result<_, crate::GraphError> {
                Ok(if cx.dest_id() == NodeId(3) {
                    crate::Transition::Complete(cx.state() + 1)
                } else {
                    crate::Transition::Continue(cx.state() + 1)
                })
            },
            crate::SearchOptions {
                parallel: false,
                ..crate::SearchOptions::new([NodeId(0)])
            },
        )?;
        assert_eq!(result.paths.len(), 1);
        assert!(graph.repo.pending_csr.get().is_none());
        drop(result);
        assert_eq!(
            graph.dfs(NodeId(0), None)?,
            [NodeId(0), NodeId(1), NodeId(2), NodeId(3)]
        );
        assert!(graph.repo.pending_csr.get().is_some());
        graph.add_edge(NodeId(0), NodeId(2), ())?;
        assert_eq!(
            graph.bfs(NodeId(0), None)?,
            [NodeId(0), NodeId(1), NodeId(3), NodeId(2)]
        );
        assert!(graph.repo.pending_csr.get().is_none());
        Ok(())
    }

    #[test]
    fn pending_rows_are_periodically_compacted() -> Result<()> {
        let mut graph = crate::Graph::from_parts([(), ()], [] as [(usize, usize, ()); 0])?;
        graph.extend([], std::iter::repeat_n((NodeId(0), NodeId(1), ()), 65_536))?;
        assert_eq!(graph.repo.pending_edges.len(), 65_536);
        graph.add_edge(NodeId(1), NodeId(0), ())?;
        assert_eq!(graph.repo.csr_dests.len(), 65_536);
        assert_eq!(graph.repo.pending_edges.len(), 1);
        assert_eq!(
            graph.repo.outgoing(NodeIndex(1)).collect::<Vec<_>>(),
            [(EdgeIndex(65_536), NodeIndex(0))]
        );
        Ok(())
    }

    #[test]
    fn grouped_edge_ids_are_visited_in_order() -> Result<()> {
        let nodes = record_batch!((ID_COL, UInt64, [0, 1, 2]))?;
        let edges = record_batch!(
            (ID_COL, UInt64, [0, 1, 2, 3]),
            (EDGE_SRC_COL, UInt64, [0, 1, 1, 1]),
            (EDGE_DEST_COL, UInt64, [2, 0, 2, 2])
        )?;
        let repo = Repo::from_tables(nodes, edges)?;
        let mut found = Vec::new();
        repo.visit_outgoing_range(NodeIndex(1), 1, 3, |edge, node| {
            found.push((edge, node));
            Ok::<_, anyhow::Error>(found.len() < 2)
        })?;
        assert_eq!(
            found,
            [(EdgeIndex(2), NodeIndex(2)), (EdgeIndex(3), NodeIndex(2))]
        );
        Ok(())
    }

    #[test]
    fn interrupted_reverse_index_can_be_rebuilt() -> Result<()> {
        let nodes = record_batch!((ID_COL, UInt64, [0, 1, 2]))?;
        let edges = record_batch!(
            (ID_COL, UInt64, [0, 1]),
            (EDGE_SRC_COL, UInt64, [0, 1]),
            (EDGE_DEST_COL, UInt64, [2, 2])
        )?;
        let repo = Repo::from_tables(nodes, edges)?;
        let interrupted = repo.try_prepare_incoming(|i| {
            if i == 1 {
                bail!("interrupted");
            }
            Ok(())
        });
        assert!(interrupted.is_err());
        assert!(repo.incoming.get().is_none());
        repo.try_prepare_incoming(|_| Ok(()))?;
        assert_eq!(
            repo.incoming(crate::NodeIndex(2)).collect::<Vec<_>>(),
            [0, 1]
        );
        repo.try_prepare_incoming(|_| panic!("expected cached index"))
    }

    #[test]
    fn interrupted_pending_csr_is_not_published_and_can_be_retried() -> Result<()> {
        use std::cell::Cell;
        let nodes = record_batch!((ID_COL, UInt64, [0, 1, 2]))?;
        let edges = record_batch!(
            (ID_COL, UInt64, [0, 1]),
            (EDGE_SRC_COL, UInt64, [0, 1]),
            (EDGE_DEST_COL, UInt64, [2, 2])
        )?;
        let mut repo = Repo::from_tables(nodes, edges)?;
        repo.append_topology(4, &[(NodeId(1), NodeId(3)), (NodeId(0), NodeId(3))])?;
        let checks = Cell::new(0);
        let result = repo.try_prepare_incoming(|_| {
            checks.set(checks.get() + 1);
            if checks.get() == 10 {
                bail!("interrupted");
            }
            Ok(())
        });
        assert!(result.is_err());
        assert!(repo.pending_csr.get().is_none());
        assert!(repo.incoming.get().is_none());
        repo.try_prepare_csr(|_| Ok(()))?;
        assert_eq!(
            repo.outgoing(NodeIndex(0)).collect::<Vec<_>>(),
            [(EdgeIndex(0), NodeIndex(2)), (EdgeIndex(3), NodeIndex(3))]
        );
        assert_eq!(
            repo.outgoing(NodeIndex(1)).collect::<Vec<_>>(),
            [(EdgeIndex(1), NodeIndex(2)), (EdgeIndex(2), NodeIndex(3))]
        );
        repo.try_prepare_incoming(|_| Ok(()))?;
        assert_eq!(
            repo.incoming(NodeIndex(3)).collect::<Vec<_>>(),
            [NodeIndex(0), NodeIndex(1)]
        );
        Ok(())
    }

    #[test]
    fn rejects_string_ids() {
        let nodes = record_batch!((ID_COL, Utf8, ["a", "b"])).unwrap();
        let edges = record_batch!(
            (ID_COL, Utf8, ["ab"]),
            (EDGE_SRC_COL, Utf8, ["a"]),
            (EDGE_DEST_COL, Utf8, ["b"])
        )
        .unwrap();
        assert!(Repo::from_tables(nodes, edges).is_err());
    }

    #[test]
    fn builds_local_ids() {
        let nodes = record_batch!((ID_COL, UInt64, [0, 1, 2])).unwrap();
        let edges = record_batch!(
            (ID_COL, UInt64, [0, 1]),
            (EDGE_SRC_COL, UInt64, [0, 1]),
            (EDGE_DEST_COL, UInt64, [1, 2])
        )
        .unwrap();
        let repo = Repo::from_tables(nodes, edges).unwrap();
        assert_eq!(outgoing_for(&repo, NodeId(0)), vec![NodeId(1)]);
        assert_eq!(repo.external_edge(crate::EdgeIndex(1)), Some(NodeId(1)));
    }

    #[test]
    fn validates_optional_type_columns() {
        let nodes = record_batch!(
            (ID_COL, Utf8, ["a", "b"]),
            (TYPE_COL, UInt32, [Some(2), None])
        )
        .unwrap();
        let edges = record_batch!(
            (ID_COL, Utf8, ["a->b"]),
            (EDGE_SRC_COL, Utf8, ["a"]),
            (EDGE_DEST_COL, Utf8, ["b"])
        )
        .unwrap();

        let err = Repo::from_tables(nodes, edges).unwrap_err().to_string();
        assert!(err.contains("'type' must be a string"));
    }

    #[test]
    fn rejects_mixed_id_modes() {
        let nodes = record_batch!((ID_COL, UInt64, [1, 2])).unwrap();
        let edges = record_batch!(
            (ID_COL, UInt64, [10]),
            (EDGE_SRC_COL, Utf8, ["1"]),
            (EDGE_DEST_COL, UInt64, [2])
        )
        .unwrap();

        let err = format!("{:#}", Repo::from_tables(nodes, edges).unwrap_err());
        assert!(err.contains("same ID type"));
    }

    #[test]
    fn rejects_nonlocal_ids_and_missing_endpoints() {
        let nodes = record_batch!((ID_COL, UInt64, [0, 0])).unwrap();
        let edges = record_batch!(
            (ID_COL, UInt64, [0]),
            (EDGE_SRC_COL, UInt64, [0]),
            (EDGE_DEST_COL, UInt64, [1])
        )
        .unwrap();
        assert!(
            Repo::from_tables(nodes, edges)
                .unwrap_err()
                .to_string()
                .contains("row index")
        );
        let nodes = record_batch!((ID_COL, UInt64, [0, 1])).unwrap();
        let edges = record_batch!(
            (ID_COL, UInt64, [0]),
            (EDGE_SRC_COL, UInt64, [0]),
            (EDGE_DEST_COL, UInt64, [2])
        )
        .unwrap();
        assert!(
            Repo::from_tables(nodes, edges)
                .unwrap_err()
                .to_string()
                .contains("missing dest")
        );
    }
}
