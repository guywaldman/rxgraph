use anyhow::{Context, Result as AnyResult};
use std::result::Result;

use crate::{
    dsl::{
        DslKernel, StateRow, StateValue, StateValues, Value,
        arrow_value::ColumnReader,
        eval::EvalCtx,
        expr::{ColumnRef, Expr},
        ops::scalar::ScalarOp,
    },
    graph::{EDGE_DEST_COL, EDGE_SRC_COL, Graph, GraphId, ID_COL, NodeIndex},
    traversal::{EdgeCtx, Kernel, Transition},
};

#[derive(Debug)]
pub(crate) struct BoundKernel {
    visit: Expr<BoundColumn>,
    next_state: Vec<(usize, Expr<BoundColumn>)>,
    stop: Expr<BoundColumn>,
    emit: Option<Expr<BoundColumn>>,
    names: Vec<String>,
    initial_state: StateValues,
}

impl BoundKernel {
    pub(crate) fn bind(graph: &Graph, kernel: DslKernel) -> AnyResult<Self> {
        let names = state_names(&kernel.initial_state, &kernel.next_state);
        let mut bind = |column| BoundColumn::bind(graph, column, &names);

        Ok(Self {
            visit: kernel.visit.try_map_column(&mut bind)?,
            next_state: kernel
                .next_state
                .into_iter()
                .map(|(name, expr)| {
                    Ok((
                        state_index(&names, &name).unwrap(),
                        expr.try_map_column(&mut bind)?,
                    ))
                })
                .collect::<AnyResult<_>>()?,
            stop: kernel.stop.try_map_column(&mut bind)?,
            emit: kernel
                .emit
                .map(|expr| expr.try_map_column(&mut bind))
                .transpose()?,
            names: names.clone(),
            initial_state: normalize_state(kernel.initial_state, &names),
        })
    }

    pub(crate) fn initial_state(&self) -> &StateValues {
        &self.initial_state
    }

    pub(crate) fn visit(&self, ctx: &EvalCtx<'_>) -> AnyResult<bool> {
        self.visit.eval(ctx)?.truthy()
    }

    pub(crate) fn next_state(
        &self,
        current: &[StateValue],
        ctx: &EvalCtx<'_>,
    ) -> AnyResult<StateValues> {
        let mut next = current.iter().cloned().collect::<StateValues>();
        for (index, expr) in &self.next_state {
            next[*index] = StateValue::new(expr.eval(ctx)?);
        }
        Ok(next)
    }

    pub(crate) fn stop(&self, ctx: &EvalCtx<'_>) -> AnyResult<bool> {
        self.stop.eval(ctx)?.truthy()
    }

    pub(crate) fn state_row(&self, state: &[StateValue]) -> StateRow {
        self.names
            .iter()
            .cloned()
            .zip(state.iter().map(StateValue::to_value))
            .collect()
    }
}

/// The DSL is just another kernel: every per-edge call rebuilds an [`EvalCtx`]
/// from the [`EdgeCtx`] and delegates to the inherent methods above.
impl Kernel for BoundKernel {
    type State = StateValues;

    fn initial_state(
        &self,
        _graph: &Graph,
        _start: NodeIndex,
    ) -> Result<Self::State, crate::GraphError> {
        // The DSL's initial state is independent of the start node.
        Ok(self.initial_state().clone())
    }

    fn transition(
        &self,
        cx: &EdgeCtx<'_, Self::State>,
    ) -> Result<Transition<Self::State>, crate::GraphError> {
        let ctx = EvalCtx::new(cx.graph(), cx.src(), cx.dest(), cx.edge(), cx.state());
        if !BoundKernel::visit(self, &ctx)? {
            return Ok(Transition::Reject);
        }
        let state = BoundKernel::next_state(self, cx.state(), &ctx)?;
        let child = EvalCtx::new(cx.graph(), cx.src(), cx.dest(), cx.edge(), &state);
        Ok(if BoundKernel::stop(self, &child)? {
            Transition::Complete(state)
        } else if let Some(emit) = &self.emit
            && emit.eval(&child)?.truthy()?
        {
            Transition::Yield(state)
        } else {
            Transition::Continue(state)
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) enum BoundColumn {
    SrcId,
    DestId,
    EdgeIndex,
    Src(ColumnReader),
    Dest(ColumnReader),
    Edge(ColumnReader),
    State(usize),
    MissingState,
}

impl BoundColumn {
    fn bind(graph: &Graph, column: ColumnRef, names: &[String]) -> AnyResult<Self> {
        Ok(match column {
            ColumnRef::SrcId => Self::SrcId,
            ColumnRef::DestId => Self::DestId,
            ColumnRef::EdgeIndex => Self::EdgeIndex,
            ColumnRef::SrcField(name) if name == ID_COL => Self::SrcId,
            ColumnRef::SrcField(name) => {
                Self::Src(ColumnReader::bind(graph.node_payloads(), &name)?)
            }
            ColumnRef::DestField(name) if name == ID_COL => Self::DestId,
            ColumnRef::DestField(name) => {
                Self::Dest(ColumnReader::bind(graph.node_payloads(), &name)?)
            }
            ColumnRef::EdgeField(name) if name == ID_COL => Self::EdgeIndex,
            ColumnRef::EdgeField(name) if name == EDGE_SRC_COL => Self::SrcId,
            ColumnRef::EdgeField(name) if name == EDGE_DEST_COL => Self::DestId,
            ColumnRef::EdgeField(name) => {
                Self::Edge(ColumnReader::bind(graph.edge_payloads(), &name)?)
            }
            ColumnRef::State(name) => state_index(names, &name)
                .map(Self::State)
                .unwrap_or(Self::MissingState),
        })
    }

    pub(crate) fn value(&self, ctx: &EvalCtx<'_>) -> AnyResult<Value> {
        match self {
            Self::SrcId => graph_id_value(
                ctx.graph
                    .repo
                    .external_node(ctx.src)
                    .context("missing src id")?,
            ),
            Self::DestId => graph_id_value(
                ctx.graph
                    .repo
                    .external_node(ctx.dest)
                    .context("missing dest id")?,
            ),
            Self::EdgeIndex => graph_id_value(
                ctx.graph
                    .repo
                    .external_edge(ctx.edge)
                    .context("missing edge id")?,
            ),
            Self::Src(reader) => reader.value(ctx.src as usize),
            Self::Dest(reader) => reader.value(ctx.dest as usize),
            Self::Edge(reader) => reader.value(ctx.edge as usize),
            Self::State(index) => Ok(ctx.state[*index].to_value()),
            Self::MissingState => Ok(Value::Null),
        }
    }

    pub(crate) fn eval_scalar_literal(
        &self,
        ctx: &EvalCtx<'_>,
        op: ScalarOp,
        literal: &Value,
        reverse: bool,
    ) -> AnyResult<Option<Value>> {
        match self {
            Self::Src(reader) => reader.eval_scalar_literal(ctx.src as usize, op, literal, reverse),
            Self::Dest(reader) => {
                reader.eval_scalar_literal(ctx.dest as usize, op, literal, reverse)
            }
            Self::Edge(reader) => {
                reader.eval_scalar_literal(ctx.edge as usize, op, literal, reverse)
            }
            Self::SrcId | Self::DestId | Self::EdgeIndex | Self::State(_) | Self::MissingState => {
                Ok(None)
            }
        }
    }
}

fn graph_id_value(id: GraphId<'_>) -> AnyResult<Value> {
    Ok(match id {
        GraphId::U64(value) => Value::U64(value),
        GraphId::Str(value) => Value::Str(std::sync::Arc::from(value)),
    })
}

fn state_names(initial: &StateRow, next: &[(String, Expr<ColumnRef>)]) -> Vec<String> {
    let mut names = initial
        .iter()
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    names.extend(next.iter().map(|(name, _)| name.clone()));
    names.sort();
    names.dedup();
    names
}

fn normalize_state(state: StateRow, names: &[String]) -> StateValues {
    names
        .iter()
        .map(|name| {
            state
                .binary_search_by(|(key, _)| key.as_str().cmp(name))
                .ok()
                .map(|i| StateValue::new(state[i].1.clone()))
                .unwrap_or_else(|| StateValue::new(Value::Null))
        })
        .collect::<StateValues>()
}

fn state_index(names: &[String], name: &str) -> Option<usize> {
    names.binary_search_by(|key| key.as_str().cmp(name)).ok()
}
