//! Checks that expanded BFS prefixes share target bounds.
use rxgraph::ColumnarGraph;
use std::borrow::Cow;
use std::result::Result;
use std::{alloc::System, sync::Arc};

use anyhow::Result as AnyResult;
use arrow::array::{ArrayRef, RecordBatch, UInt64Array};
use rxgraph::{
    Graph, NodeId, SearchOptions, TargetOptions, Transition, TraversalStrategy,
    plugin::ColumnarEdgeCtx as EdgeCtx, plugin::ColumnarKernel as Kernel,
    plugin::ColumnarTargetCtx as TargetCtx,
};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

const CHAIN: u64 = 1024;

struct ManyTargets {
    targets: u64,
}
impl Kernel for ManyTargets {
    type State = ();
    fn initial_state(&self, _: &ColumnarGraph, _: NodeId) -> Result<(), rxgraph::GraphError> {
        Ok(())
    }
    fn transition(&self, cx: &EdgeCtx<'_, ()>) -> Result<Transition<()>, rxgraph::GraphError> {
        Ok(if cx.dest_id().0 as u64 > CHAIN {
            Transition::Complete(())
        } else {
            Transition::Continue(())
        })
    }
    fn possible_targets<'a>(
        &'a self,
        cx: &TargetCtx<'_, ()>,
    ) -> Result<Option<Cow<'a, [NodeId]>>, rxgraph::GraphError> {
        Ok((match cx {
            TargetCtx::Start { .. } => Some(
                (1..=self.targets)
                    .map(|n| NodeId((CHAIN + n) as usize))
                    .collect(),
            ),
            TargetCtx::Edge { .. } => None,
        })
        .map(Cow::Owned))
    }
}

fn graph(targets: u64) -> AnyResult<ColumnarGraph> {
    let mut src = Vec::new();
    let mut dest = Vec::new();
    for node in 0..CHAIN {
        src.push(node);
        dest.push(node + 1);
    }
    for n in 1..=targets {
        src.push(CHAIN);
        dest.push(CHAIN + n);
    }
    let column = |values| Arc::new(UInt64Array::from(values)) as ArrayRef;
    let nodes =
        RecordBatch::try_from_iter([("id", column((0..=CHAIN + targets).collect::<Vec<_>>()))])?;
    let edges = RecordBatch::try_from_iter([
        ("id", column((0..src.len() as u64).collect::<Vec<_>>())),
        ("src", column(src)),
        ("dest", column(dest)),
    ])?;
    Ok(Graph::from_arrow(nodes, edges)?)
}

fn retained_search_bytes(
    graph: &ColumnarGraph,
    targets: u64,
    release_expanded: bool,
) -> AnyResult<i64> {
    let region = Region::new(GLOBAL);
    let run = SearchOptions {
        start_nodes: vec![NodeId(0)],
        strategy: TraversalStrategy::BreadthFirst,
        parallel: false,
        ..Default::default()
    };
    let options = TargetOptions {
        reverse: false,
        release_expanded,
    };
    let run = run.with_optimizations(options);
    let mut stream = graph.search_batches(ManyTargets { targets }, run, 1)?;
    let first = stream.next().expect("first result")?;
    assert_eq!(first[0].nodes.len(), CHAIN as usize + 2);
    drop(first);
    let stats = region.change();
    let retained = stats.bytes_allocated as i64 - stats.bytes_deallocated as i64;
    stream.close();
    Ok(retained)
}

#[test]
fn expanded_prefixes_share_large_target_bounds() -> AnyResult<()> {
    let small = graph(16)?;
    let large = graph(128)?;
    let small_gap =
        retained_search_bytes(&small, 16, false)? - retained_search_bytes(&small, 16, true)?;
    let large_gap =
        retained_search_bytes(&large, 128, false)? - retained_search_bytes(&large, 128, true)?;
    // Separate retained-state slots have a fixed cost. Deep-copying target
    // bounds at every prefix would grow the gap with the number of targets.
    assert!(
        (large_gap - small_gap).abs() < 16 * 1024,
        "retained target bounds should be shared: small gap={small_gap}, large gap={large_gap}"
    );
    Ok(())
}
