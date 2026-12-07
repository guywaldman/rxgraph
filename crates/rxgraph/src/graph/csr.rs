use anyhow::{Result, bail};

use super::repo::{EdgeIndex, NodeIndex};

/// Type used for CSR row offsets. `u32` keeps per-node overhead small; edge counts are
/// already bounded by `EdgeIndex = u32`, so offsets cannot exceed `u32::MAX`.
pub(crate) type Offset = u32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Csr {
    pub(crate) offsets: Vec<Offset>,
    pub(crate) edge_ids: Vec<EdgeIndex>,
    pub(crate) dests: Vec<NodeIndex>,
}

/// Constructs a CSR (Compressed Sparse Row) data structure for outgoing edges.
pub(crate) fn build_csr(node_count: usize, edges: &[(NodeIndex, NodeIndex)]) -> Result<Csr> {
    if edges.len() > Offset::MAX as usize {
        bail!(
            "too many edges for u32 CSR offsets ({} > {})",
            edges.len(),
            Offset::MAX
        );
    }

    let mut offsets = vec![0 as Offset; node_count + 1];

    for &(src, _dest) in edges {
        offsets[usize::from(src) + 1] += 1;
    }

    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }

    if edges.windows(2).all(|pair| pair[0].0 <= pair[1].0) {
        return Ok(Csr {
            offsets,
            edge_ids: (0..edges.len())
                .map(|index| EdgeIndex(index as u32))
                .collect(),
            dests: edges.iter().map(|&(_, dest)| dest).collect(),
        });
    }

    let mut edge_ids = vec![EdgeIndex(0); edges.len()];
    let mut dests = vec![NodeIndex(0); edges.len()];
    let mut cursor = offsets.clone();

    for (edge_id, &(src, dest)) in edges.iter().enumerate() {
        let pos = cursor[usize::from(src)] as usize;
        edge_ids[pos] = EdgeIndex(edge_id as u32);
        dests[pos] = dest;
        cursor[usize::from(src)] += 1;
    }

    Ok(Csr {
        offsets,
        edge_ids,
        dests,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_empty_graph() {
        let csr = build_csr(3, &[]).unwrap();

        assert_eq!(
            csr,
            Csr {
                offsets: vec![0, 0, 0, 0],
                edge_ids: vec![],
                dests: vec![],
            }
        );
    }

    #[test]
    fn builds_csr_grouped_by_src() {
        let csr = build_csr(
            4,
            &[
                (crate::NodeIndex(0), crate::NodeIndex(1)),
                (crate::NodeIndex(2), crate::NodeIndex(3)),
                (crate::NodeIndex(0), crate::NodeIndex(2)),
                (crate::NodeIndex(3), crate::NodeIndex(0)),
            ],
        )
        .unwrap();

        assert_eq!(csr.offsets, vec![0, 2, 2, 3, 4]);
        assert_eq!(csr.edge_ids, vec![0, 2, 1, 3]);
        assert_eq!(csr.dests, vec![1, 2, 3, 0]);
    }
}
