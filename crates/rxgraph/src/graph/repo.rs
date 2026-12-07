use std::{
    collections::{HashMap, HashSet},
    convert::Infallible,
    fmt,
    sync::{Arc, OnceLock},
};

use anyhow::{Context, Result, bail};
use arrow::array::{
    Array, LargeStringArray, RecordBatch, StringArray, StringViewArray, UInt64Array,
};
use arrow_schema::{DataType, FieldRef, Schema};

use crate::{
    arrow::validate_field_exists,
    graph::csr::{Csr, Offset, build_csr},
};

/// Graph-local node index used for traversal and storage.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeIndex(pub u32);

/// Graph-local edge index used for traversal and storage.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EdgeIndex(pub u32);

macro_rules! index_conversions {
    ($type:ident) => {
        impl $type {
            pub const MAX: Self = Self(u32::MAX);
        }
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
index_conversions!(NodeIndex);
index_conversions!(EdgeIndex);

pub const ID_COL: &str = "id";
pub const TYPE_COL: &str = "type";

pub const EDGE_SRC_COL: &str = "src";
pub const EDGE_DEST_COL: &str = "dest";

const NODE_TOPOLOGY_COLS: &[&str] = &[ID_COL];
const EDGE_TOPOLOGY_COLS: &[&str] = &[ID_COL, EDGE_SRC_COL, EDGE_DEST_COL];

/// A graph ID, represented by an unsigned integer or a borrowed or owned string.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GraphId<'a> {
    /// An unsigned integer ID.
    U64(u64),
    /// A string ID.
    Str(std::borrow::Cow<'a, str>),
}

impl GraphId<'_> {
    /// Borrow this ID without copying a string.
    pub fn as_ref(&self) -> GraphId<'_> {
        match self {
            Self::U64(value) => GraphId::U64(*value),
            Self::Str(value) => GraphId::Str(std::borrow::Cow::Borrowed(value.as_ref())),
        }
    }
    /// Convert this ID into an owned value.
    pub fn into_owned(self) -> GraphId<'static> {
        match self {
            Self::U64(value) => GraphId::U64(value),
            Self::Str(value) => GraphId::Str(std::borrow::Cow::Owned(value.into_owned())),
        }
    }
}
impl From<u64> for GraphId<'_> {
    fn from(value: u64) -> Self {
        Self::U64(value)
    }
}
impl<'a> From<&'a str> for GraphId<'a> {
    fn from(value: &'a str) -> Self {
        Self::Str(value.into())
    }
}
impl<'a> From<&'a String> for GraphId<'a> {
    fn from(value: &'a String) -> Self {
        Self::Str(value.as_str().into())
    }
}
impl From<String> for GraphId<'_> {
    fn from(value: String) -> Self {
        Self::Str(value.into())
    }
}
impl fmt::Display for GraphId<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::U64(value) => write!(f, "{value}"),
            Self::Str(value) => write!(f, "{value:?}"),
        }
    }
}

macro_rules! graph_reference {
    ($(#[$doc:meta])* $name:ident, $index:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        pub enum $name<'a> { Id(GraphId<'a>), Index($index) }
        impl $name<'_> {
            pub fn as_ref(&self) -> $name<'_> {
                match self { Self::Id(id) => $name::Id(id.as_ref()), Self::Index(index) => $name::Index(*index) }
            }
            pub fn into_owned(self) -> $name<'static> {
                match self { Self::Id(id) => $name::Id(id.into_owned()), Self::Index(index) => $name::Index(index) }
            }
        }
        impl<'a> From<GraphId<'a>> for $name<'a> { fn from(id: GraphId<'a>) -> Self { Self::Id(id) } }
        impl<'a> From<$index> for $name<'a> { fn from(index: $index) -> Self { Self::Index(index) } }
        impl<'a> From<u64> for $name<'a> { fn from(id: u64) -> Self { Self::Id(id.into()) } }
        impl<'a> From<&'a str> for $name<'a> { fn from(id: &'a str) -> Self { Self::Id(id.into()) } }
        impl<'a> From<&'a String> for $name<'a> { fn from(id: &'a String) -> Self { Self::Id(id.into()) } }
        impl<'a> From<String> for $name<'a> { fn from(id: String) -> Self { Self::Id(id.into()) } }
        impl fmt::Display for $name<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self { Self::Id(id) => id.fmt(f), Self::Index(index) => write!(f, "index {index}") }
            }
        }
    };
}

graph_reference!(
    /// A node identified by its graph ID or graph-local index.
    NodeRef,
    NodeIndex
);
graph_reference!(
    /// An edge identified by its graph ID or graph-local index.
    EdgeRef,
    EdgeIndex
);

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

    identity: Identity,
    edge_lookup: OnceLock<EdgeLookup>,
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

#[derive(Debug)]
enum Identity {
    U64Contiguous {
        node_count: usize,
        edge_count: usize,
    },
    U64 {
        nodes: Vec<u64>,
        edges: Vec<u64>,
        node_lookup: HashMap<u64, NodeIndex>,
    },
    Str {
        nodes: Vec<Arc<str>>,
        edges: Vec<Arc<str>>,
        node_lookup: HashMap<Arc<str>, NodeIndex>,
    },
}

#[derive(Debug)]
enum EdgeLookup {
    U64(HashMap<u64, EdgeIndex>),
    Str(HashMap<Arc<str>, EdgeIndex>),
}

impl Identity {
    #[cfg(any(feature = "python", test))]
    fn is_contiguous_u64(&self) -> bool {
        matches!(self, Self::U64Contiguous { .. })
    }

    #[cfg(any(feature = "python", test))]
    fn internal_node_u64(&self, external: u64) -> Option<NodeIndex> {
        match self {
            Self::U64Contiguous { node_count, .. } if (external as usize) < *node_count => {
                Some(NodeIndex(external as u32))
            }
            Self::U64 { node_lookup, .. } => node_lookup.get(&external).copied(),
            _ => None,
        }
    }

    #[cfg(any(feature = "python", test))]
    fn external_node_u64(&self, internal: NodeIndex) -> Option<u64> {
        match self {
            Self::U64Contiguous { node_count, .. } if (usize::from(internal)) < *node_count => {
                Some(u64::from(internal))
            }
            Self::U64 { nodes, .. } => nodes.get(usize::from(internal)).copied(),
            _ => None,
        }
    }

    fn internal_node(&self, external: GraphId<'_>) -> Option<NodeIndex> {
        match (self, external) {
            (Self::U64Contiguous { node_count, .. }, GraphId::U64(value))
                if (value as usize) < *node_count =>
            {
                Some(NodeIndex(value as u32))
            }
            (Self::U64 { node_lookup, .. }, GraphId::U64(value)) => {
                node_lookup.get(&value).copied()
            }
            (Self::Str { node_lookup, .. }, GraphId::Str(value)) => {
                node_lookup.get(value.as_ref()).copied()
            }
            _ => None,
        }
    }

    fn external_node(&self, internal: NodeIndex) -> Option<GraphId<'_>> {
        match self {
            Self::U64Contiguous { node_count, .. } if (usize::from(internal)) < *node_count => {
                Some(GraphId::U64(u64::from(internal)))
            }
            Self::U64Contiguous { .. } => None,
            Self::U64 { nodes, .. } => nodes.get(usize::from(internal)).copied().map(GraphId::U64),
            Self::Str { nodes, .. } => nodes
                .get(usize::from(internal))
                .map(|value| GraphId::Str(value.as_ref().into())),
        }
    }

    fn external_edge(&self, internal: EdgeIndex) -> Option<GraphId<'_>> {
        match self {
            Self::U64Contiguous { edge_count, .. } if (usize::from(internal)) < *edge_count => {
                Some(GraphId::U64(u64::from(internal)))
            }
            Self::U64Contiguous { .. } => None,
            Self::U64 { edges, .. } => edges.get(usize::from(internal)).copied().map(GraphId::U64),
            Self::Str { edges, .. } => edges
                .get(usize::from(internal))
                .map(|value| GraphId::Str(value.as_ref().into())),
        }
    }
}

impl Repo {
    #[cfg(any(feature = "python", test))]
    pub(crate) fn is_contiguous_u64(&self) -> bool {
        self.identity.is_contiguous_u64()
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn has_u64_ids(&self) -> bool {
        matches!(
            self.identity,
            Identity::U64Contiguous { .. } | Identity::U64 { .. }
        )
    }

    pub(crate) fn internal_edge(&self, id: GraphId<'_>) -> Option<EdgeIndex> {
        match (&self.identity, id) {
            (Identity::U64Contiguous { edge_count, .. }, GraphId::U64(id)) => {
                (id < *edge_count as u64).then_some(EdgeIndex(id as u32))
            }
            (Identity::U64 { edges, .. }, GraphId::U64(id)) => {
                let EdgeLookup::U64(lookup) = self.edge_lookup.get_or_init(|| {
                    EdgeLookup::U64(
                        edges
                            .iter()
                            .enumerate()
                            .map(|(index, &id)| (id, EdgeIndex(index as u32)))
                            .collect(),
                    )
                }) else {
                    unreachable!()
                };
                lookup.get(&id).copied()
            }
            (Identity::Str { edges, .. }, GraphId::Str(id)) => {
                let EdgeLookup::Str(lookup) = self.edge_lookup.get_or_init(|| {
                    EdgeLookup::Str(
                        edges
                            .iter()
                            .enumerate()
                            .map(|(index, id)| (Arc::clone(id), EdgeIndex(index as u32)))
                            .collect(),
                    )
                }) else {
                    unreachable!()
                };
                lookup.get(id.as_ref()).copied()
            }
            _ => None,
        }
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
        self.identity.internal_node_u64(external)
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn external_node_u64(&self, internal: NodeIndex) -> Option<u64> {
        self.identity.external_node_u64(internal)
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

    pub(crate) fn internal_node(&self, external: GraphId<'_>) -> Option<NodeIndex> {
        self.identity.internal_node(external)
    }

    pub(crate) fn external_node(&self, internal: NodeIndex) -> Option<GraphId<'_>> {
        self.identity.external_node(internal)
    }

    pub(crate) fn external_edge(&self, internal: EdgeIndex) -> Option<GraphId<'_>> {
        self.identity.external_edge(internal)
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

    pub(crate) fn from_edges<'id, I: Into<GraphId<'id>>>(
        nodes: impl IntoIterator<Item = I>,
        edges: impl IntoIterator<Item = (I, I, I)>,
    ) -> Result<Self> {
        let mut nodes = nodes.into_iter().map(Into::into).peekable();
        let mut edges = edges
            .into_iter()
            .map(|(id, src, dest)| (id.into(), src.into(), dest.into()))
            .peekable();
        let first = nodes
            .peek()
            .cloned()
            .or_else(|| edges.peek().map(|row| row.0.clone()));
        let topology = if matches!(first, Some(GraphId::Str(_))) {
            let string_id = |id| match id {
                GraphId::Str(value) => Ok(value),
                GraphId::U64(_) => bail!("node and edge IDs must all be integers or all strings"),
            };
            collect_str(
                nodes.map(string_id),
                edges
                    .map(|(id, src, dest)| Ok((string_id(id)?, string_id(src)?, string_id(dest)?))),
            )?
        } else {
            let integer_id = |id| match id {
                GraphId::U64(value) => Ok(value),
                GraphId::Str(_) => bail!("node and edge IDs must all be integers or all strings"),
            };
            collect_u64(
                nodes.map(integer_id),
                edges.map(|(id, src, dest)| {
                    Ok((integer_id(id)?, integer_id(src)?, integer_id(dest)?))
                }),
            )?
        };
        let node_count = match &topology.identity {
            Identity::U64Contiguous { node_count, .. } => *node_count,
            Identity::U64 { nodes, .. } => nodes.len(),
            Identity::Str { nodes, .. } => nodes.len(),
        };
        let edge_count = topology.edge_endpoints.len();
        Self::from_topology(
            topology,
            empty_payload(node_count)?,
            empty_payload(edge_count)?,
        )
    }

    fn from_topology(
        Preprocessed {
            identity,
            edge_endpoints,
        }: Preprocessed,
        nodes: RecordBatch,
        edges: RecordBatch,
    ) -> Result<Self> {
        let node_count = nodes.num_rows();
        let Csr {
            offsets: csr_offsets,
            edge_ids,
            dests: csr_dests,
        } = build_csr(node_count, &edge_endpoints).context("failed to construct CSR")?;
        let edge_count = edge_endpoints.len();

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
            identity,
            edge_lookup: OnceLock::new(),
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
    identity: Identity,
    edge_endpoints: Vec<(NodeIndex, NodeIndex)>,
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
        IdMode::Str => preprocess_str(nodes, edges),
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
    let node_capacity = nodes.size_hint().0;
    let edge_capacity = edges.size_hint().0;
    let mut node_lookup = HashMap::with_capacity(node_capacity);
    let mut nodes_out = Vec::with_capacity(node_capacity);
    for (row, id) in nodes.enumerate() {
        let id = id?;
        let internal = NodeIndex(checked_id(row, "node")?);
        if node_lookup.insert(id, internal).is_some() {
            bail!("duplicate node id {id}");
        }
        nodes_out.push(id);
    }

    let mut edges_out = Vec::with_capacity(edge_capacity);
    let mut edge_lookup = HashMap::with_capacity(edge_capacity);
    let mut edge_endpoints = Vec::with_capacity(edge_capacity);
    for (row, edge) in edges.enumerate() {
        let (id, src_external, dest_external) = edge?;
        if edge_lookup.insert(id, ()).is_some() {
            bail!("duplicate edge id {id}");
        }
        let src = *node_lookup
            .get(&src_external)
            .with_context(|| format!("edge row {row} references missing src {src_external}"))?;
        let dest = *node_lookup
            .get(&dest_external)
            .with_context(|| format!("edge row {row} references missing dest {dest_external}"))?;
        checked_id(row, "edge")?;
        edges_out.push(id);
        edge_endpoints.push((src, dest));
    }

    let identity = if nodes_out
        .iter()
        .enumerate()
        .all(|(row, &id)| id == row as u64)
        && edges_out
            .iter()
            .enumerate()
            .all(|(row, &id)| id == row as u64)
    {
        Identity::U64Contiguous {
            node_count: nodes_out.len(),
            edge_count: edges_out.len(),
        }
    } else {
        Identity::U64 {
            nodes: nodes_out,
            edges: edges_out,
            node_lookup,
        }
    };

    Ok(Preprocessed {
        identity,
        edge_endpoints,
    })
}

fn preprocess_str(nodes: &RecordBatch, edges: &RecordBatch) -> Result<Preprocessed> {
    let node_ids = str_col(nodes, ID_COL)?;
    let edge_ids = str_col(edges, ID_COL)?;
    let edge_srcs = str_col(edges, EDGE_SRC_COL)?;
    let edge_dests = str_col(edges, EDGE_DEST_COL)?;

    collect_str(
        (0..nodes.num_rows()).map(|row| {
            node_ids
                .value(row)
                .with_context(|| format!("nodes row {row} has null id"))
        }),
        (0..edges.num_rows()).map(|row| {
            Ok((
                edge_ids
                    .value(row)
                    .with_context(|| format!("edges row {row} has null id"))?,
                edge_srcs
                    .value(row)
                    .with_context(|| format!("edges row {row} has null src"))?,
                edge_dests
                    .value(row)
                    .with_context(|| format!("edges row {row} has null dest"))?,
            ))
        }),
    )
}

fn collect_str<S: AsRef<str> + std::fmt::Debug>(
    nodes: impl Iterator<Item = Result<S>>,
    edges: impl Iterator<Item = Result<(S, S, S)>>,
) -> Result<Preprocessed> {
    let node_capacity = nodes.size_hint().0;
    let edge_capacity = edges.size_hint().0;
    let mut node_lookup = HashMap::with_capacity(node_capacity);
    let mut nodes_out = Vec::with_capacity(node_capacity);
    for (row, id) in nodes.enumerate() {
        let id = id?;
        let internal = NodeIndex(checked_id(row, "node")?);
        let id = Arc::<str>::from(id.as_ref());
        if node_lookup.insert(id.clone(), internal).is_some() {
            bail!("duplicate node id {id:?}");
        }
        nodes_out.push(id);
    }

    let mut edge_lookup = HashSet::with_capacity(edge_capacity);
    let mut edges_out = Vec::with_capacity(edge_capacity);
    let mut edge_endpoints = Vec::with_capacity(edge_capacity);
    for (row, edge) in edges.enumerate() {
        let (id, src_external, dest_external) = edge?;
        let id = Arc::<str>::from(id.as_ref());
        if !edge_lookup.insert(id.clone()) {
            bail!("duplicate edge id {id:?}");
        }
        let src = *node_lookup
            .get(src_external.as_ref())
            .with_context(|| format!("edge row {row} references missing src {src_external:?}"))?;
        let dest = *node_lookup
            .get(dest_external.as_ref())
            .with_context(|| format!("edge row {row} references missing dest {dest_external:?}"))?;
        checked_id(row, "edge")?;
        edges_out.push(id);
        edge_endpoints.push((src, dest));
    }

    Ok(Preprocessed {
        identity: Identity::Str {
            nodes: nodes_out,
            edges: edges_out,
            node_lookup,
        },
        edge_endpoints,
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

enum StrCol<'a> {
    Utf8(&'a StringArray),
    Large(&'a LargeStringArray),
    View(&'a StringViewArray),
}

impl StrCol<'_> {
    fn value(&self, row: usize) -> Option<&str> {
        match self {
            Self::Utf8(array) => (!array.is_null(row)).then(|| array.value(row)),
            Self::Large(array) => (!array.is_null(row)).then(|| array.value(row)),
            Self::View(array) => (!array.is_null(row)).then(|| array.value(row)),
        }
    }
}

fn str_col<'a>(batch: &'a RecordBatch, col: &str) -> Result<StrCol<'a>> {
    let array = batch
        .column_by_name(col)
        .with_context(|| format!("missing '{col}' column"))?;
    match array.data_type() {
        DataType::Utf8 => Ok(StrCol::Utf8(
            array
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("validated Utf8 array"),
        )),
        DataType::LargeUtf8 => Ok(StrCol::Large(
            array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("validated LargeUtf8 array"),
        )),
        DataType::Utf8View => Ok(StrCol::View(
            array
                .as_any()
                .downcast_ref::<StringViewArray>()
                .expect("validated Utf8View array"),
        )),
        other => bail!("'{col}' must be a string column (actual type: {other})"),
    }
}

fn checked_id(index: usize, kind: &str) -> Result<u32> {
    u32::try_from(index).with_context(|| format!("too many {kind}s for u32 internal IDs"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::record_batch;

    fn outgoing_for<'a>(repo: &'a Repo, external_id: GraphId<'_>) -> Vec<GraphId<'a>> {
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
    fn builds_string_ids() {
        let nodes = record_batch!(
            (ID_COL, Utf8, ["a", "b", "c", "d"]),
            ("age", UInt32, [Some(20), None, Some(54), Some(23)])
        )
        .unwrap();
        let edges = record_batch!(
            (ID_COL, Utf8, ["a->b", "c->a", "c->d"]),
            (EDGE_SRC_COL, Utf8, ["a", "c", "c"]),
            (EDGE_DEST_COL, Utf8, ["b", "a", "d"])
        )
        .unwrap();

        let repo = Repo::from_tables(nodes, edges).unwrap();
        assert_eq!(
            outgoing_for(&repo, GraphId::Str("a".into())),
            vec![GraphId::Str("b".into())]
        );
        assert_eq!(
            outgoing_for(&repo, GraphId::Str("b".into())),
            Vec::<GraphId<'_>>::new()
        );
        assert_eq!(
            outgoing_for(&repo, GraphId::Str("c".into())),
            vec![GraphId::Str("a".into()), GraphId::Str("d".into())]
        );
        assert_eq!(
            repo.external_edge(crate::EdgeIndex(2)),
            Some(GraphId::Str("c->d".into()))
        );
    }

    #[test]
    fn builds_u64_ids() {
        let nodes = record_batch!((ID_COL, UInt64, [10, 20, 30])).unwrap();
        let edges = record_batch!(
            (ID_COL, UInt64, [100, 200]),
            (EDGE_SRC_COL, UInt64, [10, 20]),
            (EDGE_DEST_COL, UInt64, [20, 30])
        )
        .unwrap();

        let repo = Repo::from_tables(nodes, edges).unwrap();
        assert_eq!(
            outgoing_for(&repo, GraphId::U64(10)),
            vec![GraphId::U64(20)]
        );
        assert_eq!(
            repo.external_edge(crate::EdgeIndex(1)),
            Some(GraphId::U64(200))
        );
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
    fn rejects_nulls_duplicates_and_missing_endpoints() {
        let nodes = record_batch!((ID_COL, UInt64, [Some(1), Some(1)])).unwrap();
        let edges = record_batch!(
            (ID_COL, UInt64, [10]),
            (EDGE_SRC_COL, UInt64, [1]),
            (EDGE_DEST_COL, UInt64, [2])
        )
        .unwrap();
        assert!(
            Repo::from_tables(nodes, edges)
                .unwrap_err()
                .to_string()
                .contains("duplicate node id")
        );

        let nodes = record_batch!((ID_COL, Utf8, ["a", "b"])).unwrap();
        let edges = record_batch!(
            (ID_COL, Utf8, ["ab"]),
            (EDGE_SRC_COL, Utf8, ["a"]),
            (EDGE_DEST_COL, Utf8, ["missing"])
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
        assert_eq!(outgoing_for(&repo, GraphId::U64(0)), vec![GraphId::U64(1)]);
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
