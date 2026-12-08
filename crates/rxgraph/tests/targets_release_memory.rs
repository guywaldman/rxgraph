//! Checks that expanded BFS prefixes share target bounds.
use rxgraph::ColumnarGraph;
use std::borrow::Cow;
use std::result::Result;
use std::{alloc::System, sync::Arc};

use anyhow::Result as AnyResult;
use arrow::array::{ArrayRef, RecordBatch, UInt64Array};
use rxgraph::{
    Evaluation, Graph, NodeId, SearchOptions, TargetOptions, Transition, TraversalStrategy,
    plugin::ColumnarEdgeCtx as EdgeCtx, plugin::ColumnarKernel as Kernel,
    plugin::ColumnarTargetCtx as TargetCtx,
};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

const CHAIN: u64 = 1024;
const TARGETS: u64 = 16;

struct ManyTargets;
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
                (1..=TARGETS)
                    .map(|n| NodeId((CHAIN + n) as usize))
                    .collect(),
            ),
            TargetCtx::Edge { .. } => None,
        })
        .map(Cow::Owned))
    }
}

fn graph() -> AnyResult<ColumnarGraph> {
    let mut src = Vec::new();
    let mut dest = Vec::new();
    for node in 0..CHAIN {
        src.push(node);
        dest.push(node + 1);
    }
    for n in 1..=TARGETS {
        src.push(CHAIN);
        dest.push(CHAIN + n);
    }
    let column = |values| Arc::new(UInt64Array::from(values)) as ArrayRef;
    let nodes =
        RecordBatch::try_from_iter([("id", column((0..=CHAIN + TARGETS).collect::<Vec<_>>()))])?;
    let edges = RecordBatch::try_from_iter([
        ("id", column((0..src.len() as u64).collect::<Vec<_>>())),
        ("src", column(src)),
        ("dest", column(dest)),
    ])?;
    Ok(Graph::from_arrow(nodes, edges)?)
}

fn retained_search_bytes(graph: &ColumnarGraph, release_expanded: bool) -> AnyResult<i64> {
    let region = Region::new(GLOBAL);
    let run = SearchOptions {
        start_nodes: vec![NodeId(0)],
        strategy: TraversalStrategy::BreadthFirst,
        parallel: false,
        ..Default::default()
    };
    let options = TargetOptions {
        evaluation: Evaluation::Incremental,
        reverse: false,
        release_expanded,
    };
    let run = run.with_optimizations(options);
    let mut stream = graph.search_batches(ManyTargets, run, 1)?;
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
    let graph = graph()?;
    let keep = retained_search_bytes(&graph, false)?;
    let release = retained_search_bytes(&graph, true)?;
    assert!(
        (keep - release).abs() < 16 * 1024,
        "expanded target bounds should be shared: keep={keep}, release={release}"
    );
    Ok(())
}
