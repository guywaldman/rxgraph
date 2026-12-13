//! Memory benchmarking for graph construction, holding, and from-source search.
//!
//! Unlike the criterion benches (which measure time), this binary uses `stats_alloc` to
//! report allocation deltas at each stage. Run with:
//!
//! ```sh
//! cargo bench -p rxgraph --features algorithms --bench memory
//! ```
//!
//! It builds a large, sparse graph where only a small subset is reachable from the source,
//! and reports bytes allocated/RSS.

use std::{alloc::System, env, hint::black_box, sync::Arc, time::Instant};

use arrow::{
    array::{ArrayRef, UInt64Array},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use rxgraph::Graph;
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

/// Number of nodes in the synthetic graph.
const NODES: u64 = 5_000_000;
/// Length of the single reachable chain from node 0 (the "working set").
const REACHABLE_CHAIN: u64 = 5_000;

fn batch(fields: Vec<Field>, columns: Vec<ArrayRef>) -> RecordBatch {
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// Builds a graph with `NODES` contiguous u64 node ids and a single linear chain of
/// `REACHABLE_CHAIN` edges from node 0. Everything past the chain is unreachable, so a
/// search from node 0 only ever needs a tiny working set.
fn tables() -> (RecordBatch, RecordBatch) {
    let node_ids: Vec<u64> = (0..NODES).collect();
    let nodes = batch(
        vec![Field::new("id", DataType::UInt64, false)],
        vec![Arc::new(UInt64Array::from(node_ids)) as ArrayRef],
    );

    let edge_count = REACHABLE_CHAIN;
    let edge_ids: Vec<u64> = (0..edge_count).collect();
    let srcs: Vec<u64> = (0..edge_count).collect();
    let dests: Vec<u64> = (1..=edge_count).collect();
    let edges = batch(
        vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("src", DataType::UInt64, false),
            Field::new("dest", DataType::UInt64, false),
        ],
        vec![
            Arc::new(UInt64Array::from(edge_ids)) as ArrayRef,
            Arc::new(UInt64Array::from(srcs)),
            Arc::new(UInt64Array::from(dests)),
        ],
    );

    (nodes, edges)
}

fn dense_tables(edge_count: u64) -> (RecordBatch, RecordBatch) {
    let node_count = (edge_count / 5).max(2);
    let nodes = batch(
        vec![Field::new("id", DataType::UInt64, false)],
        vec![Arc::new(UInt64Array::from_iter_values(0..node_count))],
    );
    let edges = batch(
        vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("src", DataType::UInt64, false),
            Field::new("dest", DataType::UInt64, false),
        ],
        vec![
            Arc::new(UInt64Array::from_iter_values(0..edge_count)),
            Arc::new(UInt64Array::from_iter_values(
                (0..edge_count).map(|edge| edge % node_count),
            )),
            Arc::new(UInt64Array::from_iter_values(
                (0..edge_count).map(|edge| (edge + 1) % node_count),
            )),
        ],
    );
    (nodes, edges)
}

fn mib(bytes: isize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Runs the received callback inside an allocation-tracking region and reports memory use.
///
/// Two distinct numbers are reported:
/// - `retained`: net bytes still held after the call returns (allocated minus freed). This
///   is what grows the resident set. A value that escapes the closure (e.g. the graph)
///   counts here; a result that is dropped inside the closure does not.
/// - `churn`: total bytes allocated during the call, regardless of whether they were freed
///   again before returning. High churn with ~zero retained means lots of short-lived
///   allocations (e.g. WCC building one Vec per component, then handing it back and dropping
///   it), not a memory leak.
fn measure<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let region = Region::new(GLOBAL);
    let started = Instant::now();
    let value = f();
    let stats = region.change();
    let elapsed = started.elapsed();
    let retained = stats.bytes_allocated as isize - stats.bytes_deallocated as isize;
    eprintln!(
        "{label:<28} retained={:>9.2} MiB  churn={:>8.2} MiB in {:<8} allocs (freed={:.2} MiB)  {elapsed:?}",
        mib(retained),
        mib(stats.bytes_allocated as isize),
        stats.allocations,
        mib(stats.bytes_deallocated as isize),
    );
    value
}

fn main() {
    if let Some(edge_count) = env::var("RXGRAPH_MEMORY_DENSE_EDGES")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
    {
        let graph = measure("construct_dense", || {
            let (nodes, edges) = dense_tables(edge_count);
            Graph::from_arrow(nodes, edges).unwrap()
        });
        eprintln!(
            "dense topology: nodes={} edges={}",
            graph.node_count(),
            graph.edge_count()
        );
        black_box(&graph);
        return;
    }

    eprintln!("memory profile: nodes={NODES} reachable_chain={REACHABLE_CHAIN}\n");

    let (nodes, edges) = tables();

    // Construction: forward CSR + identity only. Reverse CSR is NOT built here (lazy).
    let graph = measure("construct", || Graph::from_arrow(nodes, edges).unwrap());

    // Forward-only BFS from node 0: touches only the reachable chain.
    measure("bfs_from_source", || {
        black_box(graph.bfs(0_usize, None).unwrap());
    });

    // First degree query forces the lazy reverse CSR to materialize.
    measure("in_degrees (builds rev CSR)", || {
        black_box(graph.in_degrees().count());
    });

    // Subsequent reverse-adjacency use is free (cached).
    measure("weakly_connected (rev cached)", || {
        black_box(graph.weakly_connected_components());
    });

    // Keep the graph alive so its footprint is attributed to the stages above.
    black_box(&graph);
}
