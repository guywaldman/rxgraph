use std::{
    convert::Infallible,
    fmt,
    sync::{Arc, OnceLock},
};

use anyhow::{Context, Result, bail};
use arrow::array::{Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, FieldRef, Schema};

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
    csr_offsets: Vec<Offset>,
    csr_dests: Vec<NodeIndex>,
    edge_ids: Vec<EdgeIndex>,
    node_count: usize,
    edge_count: usize,

    nodes: RecordBatch,
    edges: RecordBatch,

    /// Reverse adjacency, built lazily from the forward CSR.
    incoming: OnceLock<IncomingCsr>,

    /// Degree vectors, only used when whole-graph degree query and cached after.
    /// Search-only workloads never touch these, so construction stays cheap;
    /// degree-heavy workloads pay the O(n) build once instead of on every call.
    out_degrees: OnceLock<Vec<usize>>,
    in_degrees: OnceLock<Vec<usize>>,
    degrees: OnceLock<Vec<usize>>,
}

#[derive(Debug)]
struct IncomingCsr {
    offsets: Vec<Offset>,
    srcs: Vec<NodeIndex>,
    edge_ids: OnceLock<Vec<EdgeIndex>>,
}

impl Repo {
    #[cfg(any(feature = "python", test))]
    pub(crate) fn is_contiguous_u64(&self) -> bool {
        true
    }
    #[cfg(any(feature = "python", test))]
    pub(crate) fn has_u64_ids(&self) -> bool {
        true
    }
    pub(crate) fn internal_edge(&self, id: EdgeId) -> Option<EdgeIndex> {
        (id.0 < self.edge_count).then_some(EdgeIndex(id.0 as u32))
    }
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

    /// Replaces the payload (attribute) tables without rebuilding topology.
    ///
    /// Used by lazy graphs to swap in column-projected payload batches for a single search.
    /// The new batches must keep the original row order and count: column reads index
    /// payload arrays by internal node/edge ID, which equals the Arrow row position.
    /// Identity (`id`/`src`/`dest`) is resolved from the precomputed mapping, not these
    /// batches, so topology columns are discarded if callers include them.
    #[cfg(any(feature = "python", test))]
    pub(crate) fn set_payloads(&mut self, nodes: RecordBatch, edges: RecordBatch) -> Result<()> {
        if nodes.num_rows() != self.node_count {
            bail!(
                "projected nodes table has {} rows but topology expects {}",
                nodes.num_rows(),
                self.node_count
            );
        }
        if edges.num_rows() != self.edge_count {
            bail!(
                "projected edges table has {} rows but topology expects {}",
                edges.num_rows(),
                self.edge_count
            );
        }
        self.nodes = strip_topology_columns(nodes, NODE_TOPOLOGY_COLS)?;
        self.edges = strip_topology_columns(edges, EDGE_TOPOLOGY_COLS)?;
        Ok(())
    }

    /// Node payload batch (topology columns stripped). Row index equals internal node ID.
    pub(crate) fn node_batch(&self) -> &RecordBatch {
        &self.nodes
    }

    /// Edge payload batch (topology columns stripped). Row index equals internal edge ID.
    pub(crate) fn edge_batch(&self) -> &RecordBatch {
        &self.edges
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn internal_node_u64(&self, external: u64) -> Option<NodeIndex> {
        (external < self.node_count as u64).then_some(NodeIndex(external as u32))
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn external_node_u64(&self, internal: NodeIndex) -> Option<u64> {
        (usize::from(internal) < self.node_count).then_some(u64::from(internal))
    }
}

impl Repo {
    pub(crate) fn outgoing(&self, node: NodeIndex) -> impl Iterator<Item = (EdgeIndex, NodeIndex)> {
        let i = usize::from(node);
        let start = self.csr_offsets[i] as usize;
        let end = self.csr_offsets[i + 1] as usize;

        self.edge_ids[start..end]
            .iter()
            .copied()
            .zip(self.csr_dests[start..end].iter().copied())
    }

    pub(crate) fn outgoing_slice(&self, node: NodeIndex) -> (&[EdgeIndex], &[NodeIndex]) {
        let i = usize::from(node);
        let start = self.csr_offsets[i] as usize;
        let end = self.csr_offsets[i + 1] as usize;
        (&self.edge_ids[start..end], &self.csr_dests[start..end])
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
        (self.csr_offsets[i + 1] - self.csr_offsets[i]) as usize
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
            for src in 0..self.node_count {
                let start = self.csr_offsets[src] as usize;
                let end = self.csr_offsets[src + 1] as usize;
                for index in start..end {
                    let dest = usize::from(self.csr_dests[index]);
                    let pos = cursor[dest] as usize;
                    result[pos] = self.edge_ids[index];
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
        if self.incoming.get().is_none() {
            let incoming = self.build_incoming(check)?;
            self.incoming.get_or_init(|| incoming);
        }
        Ok(())
    }

    fn build_incoming<E>(&self, check: impl Fn(usize) -> Result<(), E>) -> Result<IncomingCsr, E> {
        let mut offsets = vec![0 as Offset; self.node_count + 1];
        for (index, &dest) in self.csr_dests.iter().enumerate() {
            check(index)?;
            offsets[usize::from(dest) + 1] += 1;
        }
        for i in 1..offsets.len() {
            check(i)?;
            offsets[i] += offsets[i - 1];
        }

        let mut srcs = vec![NodeIndex(0); self.csr_dests.len()];
        let mut cursor = offsets.clone();
        for src in 0..self.node_count {
            check(src)?;
            let start = self.csr_offsets[src] as usize;
            let end = self.csr_offsets[src + 1] as usize;
            for (offset, &dest) in self.csr_dests[start..end].iter().enumerate() {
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
            .get_or_init(|| degrees_from_offsets(&self.csr_offsets))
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
        let out = &self.csr_offsets;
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
        let topology = preprocess_graph(&nodes, &edges)?;
        Self::from_topology(
            topology,
            strip_topology_columns(nodes, NODE_TOPOLOGY_COLS)?,
            strip_topology_columns(edges, EDGE_TOPOLOGY_COLS)?,
        )
    }

    pub(crate) fn from_edges<I: Into<NodeId>>(
        nodes: impl IntoIterator<Item = I>,
        edges: impl IntoIterator<Item = (I, I, I)>,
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
            nodes,
            edges,
            node_count,
            edge_count,
            csr_offsets,
            csr_dests,
            edge_ids,
            incoming: OnceLock::new(),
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

fn preprocess_graph(nodes: &RecordBatch, edges: &RecordBatch) -> Result<Preprocessed> {
    validate_type_col(nodes, "nodes")?;
    validate_type_col(edges, "edges")?;

    let mode = id_mode(nodes, ID_COL).context("validation failed for nodes table")?;
    require_mode(edges, ID_COL, mode).context("validation failed for edges table")?;
    require_mode(edges, EDGE_SRC_COL, mode).context("validation failed for edges table")?;
    require_mode(edges, EDGE_DEST_COL, mode).context("validation failed for edges table")?;

    match mode {
        IdMode::U64 => preprocess_u64(nodes, edges),
        IdMode::Str => bail!("graph IDs must be graph-local unsigned indexes"),
    }
}

fn preprocess_u64(nodes: &RecordBatch, edges: &RecordBatch) -> Result<Preprocessed> {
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
    )
}

fn collect_u64(
    nodes: impl Iterator<Item = Result<u64>>,
    edges: impl Iterator<Item = Result<(u64, u64, u64)>>,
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
            for &(src, _) in &endpoints {
                offsets[usize::from(src) + 1] += 1;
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
            for (index, &(source, dest)) in endpoints.iter().enumerate() {
                let source = usize::from(source);
                let pos = cursor[source] as usize;
                merged_dests[pos] = dest;
                edge_ids[pos] = EdgeIndex((original + index) as u32);
                cursor[source] += 1;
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

    #[test]
    fn set_payloads_swaps_columns_and_keeps_topology() {
        let nodes = record_batch!((ID_COL, UInt64, [0, 1, 2])).unwrap();
        let edges = record_batch!(
            (ID_COL, UInt64, [0, 1]),
            (EDGE_SRC_COL, UInt64, [0, 1]),
            (EDGE_DEST_COL, UInt64, [1, 2])
        )
        .unwrap();
        let mut repo = Repo::from_tables(nodes, edges).unwrap();

        // Project to a different set of payload columns (same row counts).
        let new_nodes =
            record_batch!((ID_COL, UInt64, [0, 1, 2]), ("score", Int64, [10, 20, 30])).unwrap();
        let new_edges = record_batch!(
            (ID_COL, UInt64, [0, 1]),
            (EDGE_SRC_COL, UInt64, [0, 1]),
            (EDGE_DEST_COL, UInt64, [1, 2])
        )
        .unwrap();
        repo.set_payloads(new_nodes, new_edges).unwrap();

        // Topology is unchanged after the swap.
        assert_eq!(outgoing_for(&repo, NodeId(0)), vec![NodeId(1)]);
        assert!(repo.nodes.column_by_name(ID_COL).is_none());
        assert!(repo.edges.column_by_name(ID_COL).is_none());
        assert!(repo.edges.column_by_name(EDGE_SRC_COL).is_none());
        assert!(repo.edges.column_by_name(EDGE_DEST_COL).is_none());
        assert!(repo.nodes.column_by_name("score").is_some());
    }

    #[test]
    fn set_payloads_rejects_row_count_mismatch() {
        let nodes = record_batch!((ID_COL, UInt64, [0, 1, 2])).unwrap();
        let edges = record_batch!(
            (ID_COL, UInt64, [0]),
            (EDGE_SRC_COL, UInt64, [0]),
            (EDGE_DEST_COL, UInt64, [1])
        )
        .unwrap();
        let mut repo = Repo::from_tables(nodes, edges).unwrap();

        let bad_nodes = record_batch!((ID_COL, UInt64, [0, 1])).unwrap();
        let same_edges = record_batch!(
            (ID_COL, UInt64, [0]),
            (EDGE_SRC_COL, UInt64, [0]),
            (EDGE_DEST_COL, UInt64, [1])
        )
        .unwrap();
        let err = repo
            .set_payloads(bad_nodes, same_edges)
            .unwrap_err()
            .to_string();
        assert!(err.contains("projected nodes table has 2 rows"));
    }
}
