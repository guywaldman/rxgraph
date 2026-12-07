use std::{hint::black_box, sync::Arc, time::Instant};

use arrow::{
    array::{ArrayRef, BooleanArray, Int32Array, StringArray, UInt64Array},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use criterion::{Criterion, criterion_group, criterion_main};
use rxgraph::plugin::{ColumnarEdgeCtx, ColumnarKernel};
use rxgraph::{Graph, GraphError, NodeIndex, SearchOptions, Transition, TraversalStrategy, Value};

#[derive(Clone)]
struct RiskState {
    amount: u64,
    hops: u64,
    time: u64,
    risk: i64,
}
struct RiskKernel {
    depth: u64,
    limit: u64,
}
impl ColumnarKernel for RiskKernel {
    type State = RiskState;
    fn initial_state(&self, _: &Graph, _: NodeIndex) -> Result<RiskState, GraphError> {
        Ok(RiskState {
            amount: 0,
            hops: 0,
            time: 0,
            risk: 0,
        })
    }
    fn transition(
        &self,
        cx: &ColumnarEdgeCtx<'_, RiskState>,
    ) -> Result<Transition<RiskState>, GraphError> {
        let state = cx.state();
        if matches!(cx.edge_value("kind")?, Value::Str(ref kind) if kind.as_ref() == "noise")
            || cx.edge_value("flagged")? != Value::Bool(false)
            || cx.edge_value("success")? != Value::Bool(true)
            || cx.dest_value("frozen")? != Value::Bool(false)
            || state.hops >= self.depth
        {
            return Ok(Transition::Reject);
        }
        let amount = cx.edge_u64("amount")?.unwrap_or(0);
        if state.amount + amount > self.limit {
            return Ok(Transition::Reject);
        }
        let time = cx.edge_u64("time")?.unwrap_or(0);
        if time < state.time {
            return Ok(Transition::Reject);
        }
        let risk = match cx.dest_value("risk")? {
            Value::I64(v) => v,
            other => return Err(GraphError::message(format!("invalid risk: {other:?}"))),
        };
        if state.risk + risk > 85 {
            return Ok(Transition::Reject);
        }
        let next = RiskState {
            amount: state.amount + amount,
            hops: state.hops + 1,
            time: time + 1,
            risk: state.risk + risk,
        };
        Ok(
            if matches!(cx.dest_value("segment")?, Value::Str(ref segment) if segment.as_ref() == "cashout")
            {
                Transition::Complete(next)
            } else {
                Transition::Continue(next)
            },
        )
    }
}

fn bench_payment_risk(c: &mut Criterion) {
    let workload = Workload::new(500_000);

    let started = Instant::now();
    let graph = workload.graph();
    eprintln!(
        "rxgraph payment_risk setup: accounts={} transactions={} cases={} depth={} fanout={} build={:?}",
        workload.accounts(),
        workload.transactions(),
        workload.cases(),
        workload.depth(),
        workload.fanout(),
        started.elapsed(),
    );

    let result = graph
        .search(workload.kernel(), workload.traversal(true))
        .unwrap();
    eprintln!(
        "rxgraph payment_risk warmup: paths={} evaluated_edges={} accepted_edges={} rejected_edges={} skipped_revisits={}",
        result.paths.len(),
        result.stats.evaluated_edges,
        result.stats.accepted_edges,
        result.stats.rejected_edges,
        result.stats.skipped_revisits,
    );

    c.bench_function("payment_risk/search_serial", |b| {
        b.iter(|| {
            black_box(
                graph
                    .search(workload.kernel(), workload.traversal(false))
                    .unwrap(),
            )
        })
    });

    c.bench_function("payment_risk/search_parallel", |b| {
        b.iter(|| {
            black_box(
                graph
                    .search(workload.kernel(), workload.traversal(true))
                    .unwrap(),
            )
        })
    });

    c.bench_function("payment_risk/build_graph", |b| {
        b.iter(|| black_box(workload.graph()))
    });
}

criterion_group!(benches, bench_payment_risk);
criterion_main!(benches);

#[derive(Debug, Clone, Copy)]
struct Workload {
    scale: usize,
}

impl Workload {
    fn new(scale: usize) -> Self {
        Self {
            scale: scale.max(128),
        }
    }

    fn graph(self) -> Graph {
        Graph::from_arrow(self.accounts_table(), self.transactions_table()).unwrap()
    }

    fn traversal(self, parallel: bool) -> SearchOptions {
        SearchOptions {
            max_depth: Some(self.depth()),
            max_paths: Some(self.cases()),
            strategy: TraversalStrategy::BreadthFirst,
            parallel,
            ..SearchOptions::new((0..self.cases()).map(|case| account_id(self.chain(case)[0])))
        }
    }

    fn kernel(self) -> RiskKernel {
        RiskKernel {
            depth: self.depth() as u64,
            limit: self.limit(),
        }
    }

    fn accounts_table(self) -> RecordBatch {
        let count = self.accounts();
        let ids = (0..count).map(account_id).collect::<Vec<_>>();
        let mut segment = vec!["retail"; count];
        let mut risk = (0..count)
            .map(|i| ((i * 13) % 40) as i32)
            .collect::<Vec<_>>();
        let mut frozen = (0..count)
            .map(|i| i % self.frozen_every() == 0)
            .collect::<Vec<_>>();

        for case in 0..self.cases() {
            let chain = self.chain(case);
            for &account in &chain {
                segment[account] = "mule";
                risk[account] = 2;
                frozen[account] = false;
            }
            segment[*chain.last().unwrap()] = "cashout";
        }

        batch(
            vec![
                Field::new("id", DataType::Utf8, false),
                Field::new("segment", DataType::Utf8, false),
                Field::new("risk", DataType::Int32, false),
                Field::new("frozen", DataType::Boolean, false),
            ],
            vec![
                Arc::new(StringArray::from(ids)) as ArrayRef,
                Arc::new(StringArray::from(segment)),
                Arc::new(Int32Array::from(risk)),
                Arc::new(BooleanArray::from(frozen)),
            ],
        )
    }

    fn transactions_table(self) -> RecordBatch {
        let mut edges = Edges::default();

        for case in 0..self.cases() {
            let chain = self.chain(case);

            for (hop, pair) in chain.windows(2).enumerate() {
                edges.push(
                    pair[0],
                    pair[1],
                    140 + hop as u64,
                    hop as u64 * 10,
                    "transfer",
                    false,
                    true,
                );
            }

            // Wide rejected fanout models irrelevant transaction history and gives parallel BFS enough edge work per layer.
            for &from in chain.iter().take(chain.len() - 1) {
                for n in 0..self.fanout() {
                    let to = (from + n * 97 + case * 131 + 31) % self.accounts();
                    edges.push(
                        from,
                        to,
                        5 + (n % 30) as u64,
                        n as u64,
                        "noise",
                        true,
                        n % 11 != 0,
                    );
                }
            }
        }

        edges.into_batch()
    }

    fn accounts(self) -> usize {
        self.scale
    }

    fn depth(self) -> usize {
        ((usize::BITS - self.scale.leading_zeros()) as usize / 2).clamp(6, 10)
    }

    fn fanout(self) -> usize {
        (self.scale / self.cases() / self.depth() / 4).clamp(64, 512)
    }

    fn transactions(self) -> usize {
        self.cases() * self.depth() * (self.fanout() + 1)
    }

    fn limit(self) -> u64 {
        self.depth() as u64 * 180
    }

    fn frozen_every(self) -> usize {
        (self.scale / 200).max(7)
    }

    fn cases(self) -> usize {
        (self.scale / 4_000).clamp(64, 512)
    }

    fn chain(self, case: usize) -> Vec<usize> {
        let block = self.accounts() / self.cases();
        let base = case * block;
        let step = (block / (self.depth() + 1)).max(1);
        (0..=self.depth())
            .map(|i| (base + i * step).min(self.accounts() - 1))
            .collect()
    }
}

#[derive(Default)]
struct Edges {
    id: Vec<String>,
    src: Vec<String>,
    dest: Vec<String>,
    amount: Vec<u64>,
    time: Vec<u64>,
    kind: Vec<&'static str>,
    flagged: Vec<bool>,
    success: Vec<bool>,
}

impl Edges {
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        src: usize,
        dest: usize,
        amount: u64,
        time: u64,
        kind: &'static str,
        flagged: bool,
        success: bool,
    ) {
        self.id.push(format!("tx{:08}", self.id.len()));
        self.src.push(account_id(src));
        self.dest.push(account_id(dest));
        self.amount.push(amount);
        self.time.push(time);
        self.kind.push(kind);
        self.flagged.push(flagged);
        self.success.push(success);
    }

    fn into_batch(self) -> RecordBatch {
        batch(
            vec![
                Field::new("id", DataType::Utf8, false),
                Field::new("src", DataType::Utf8, false),
                Field::new("dest", DataType::Utf8, false),
                Field::new("amount", DataType::UInt64, false),
                Field::new("time", DataType::UInt64, false),
                Field::new("kind", DataType::Utf8, false),
                Field::new("flagged", DataType::Boolean, false),
                Field::new("success", DataType::Boolean, false),
            ],
            vec![
                Arc::new(StringArray::from(self.id)) as ArrayRef,
                Arc::new(StringArray::from(self.src)),
                Arc::new(StringArray::from(self.dest)),
                Arc::new(UInt64Array::from(self.amount)),
                Arc::new(UInt64Array::from(self.time)),
                Arc::new(StringArray::from(self.kind)),
                Arc::new(BooleanArray::from(self.flagged)),
                Arc::new(BooleanArray::from(self.success)),
            ],
        )
    }
}

fn batch(fields: Vec<Field>, columns: Vec<ArrayRef>) -> RecordBatch {
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

fn account_id(i: usize) -> String {
    format!("acct{i:08}")
}
