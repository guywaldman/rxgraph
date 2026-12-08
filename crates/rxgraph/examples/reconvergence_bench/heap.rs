//! Shared state/kernel fixtures for the memory and latency experiments.
use rxgraph::ColumnarGraph;
use std::result::Result;
use std::{
    hash::Hash,
    marker::PhantomData,
    sync::{Arc, atomic::Ordering},
};

use crate::fixture::{State, WorkKernel};
use rxgraph::{
    NodeId, Transition, plugin::ColumnarEdgeCtx as EdgeCtx, plugin::ColumnarKernel as Kernel,
};

pub(crate) trait Buffer: Clone + Eq + Hash + Send + Sync + 'static {
    fn new(values: Vec<u64>) -> Self;
    fn values(&self) -> &[u64];
}
impl Buffer for Vec<u64> {
    fn new(values: Vec<u64>) -> Self {
        values
    }
    fn values(&self) -> &[u64] {
        self
    }
}
impl Buffer for Arc<Vec<u64>> {
    fn new(values: Vec<u64>) -> Self {
        Arc::new(values)
    }
    fn values(&self) -> &[u64] {
        self
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct HeapState<B> {
    pub(crate) meta: State<0>,
    pub(crate) buffer: B,
}

pub(crate) struct HeapKernel<'a, B, const COUNT: bool> {
    pub(crate) inner: WorkKernel<'a, 0, COUNT>,
    pub(crate) words: usize,
    pub(crate) marker: PhantomData<B>,
}
impl<B: Buffer, const COUNT: bool> Kernel for HeapKernel<'_, B, COUNT> {
    type State = HeapState<B>;
    fn initial_state(
        &self,
        graph: &ColumnarGraph,
        start: NodeId,
    ) -> Result<Self::State, rxgraph::GraphError> {
        let meta = self.inner.initial_state(graph, start)?;
        let mut values = (0..self.words).map(|i| i as u64 + 19).collect::<Vec<_>>();
        values[0] = meta.score;
        Ok(HeapState {
            meta,
            buffer: B::new(values),
        })
    }
    fn transition(
        &self,
        cx: &EdgeCtx<'_, Self::State>,
    ) -> Result<Transition<Self::State>, rxgraph::GraphError> {
        if COUNT {
            self.inner.calls.fetch_add(1, Ordering::Relaxed);
        }
        let step = cx.edge_field(&self.inner.case.step).unwrap();
        let choice = cx.edge_field(&self.inner.case.choice).unwrap();
        let mut meta = cx.state().meta;
        meta.depth += 1;
        meta.score = meta.score.wrapping_add(step + 1);
        if step < self.inner.case.route_bits * 2 && choice != 0 {
            meta.route = meta.route * 2 + choice;
        }
        let mut values = cx.state().buffer.values().to_vec();
        values[0] = meta.score;
        let state = HeapState {
            meta,
            buffer: B::new(values),
        };
        Ok(if cx.edge_field(&self.inner.case.terminal).unwrap() {
            Transition::Complete(state)
        } else {
            Transition::Continue(state)
        })
    }
}
