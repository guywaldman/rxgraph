//! An implicit graph over grid coordinates, shared by the Rust and Python demos.

use std::result::Result;

use rxgraph::{EdgeCtx, GraphError, ImplicitGraph, Kernel, SearchOptions, StartCtx, Transition};

pub(super) type Point = (i64, i64);

/// Returns the shortest route within the depth limit, if one exists.
pub(super) fn find_path(
    start: Point,
    goal: Point,
    max_depth: usize,
    neighbors: impl Fn(Point) -> Result<Vec<Point>, GraphError>,
) -> Result<Option<Vec<Point>>, GraphError> {
    if start == goal {
        return Ok(Some(vec![start]));
    }
    let graph = ImplicitGraph::new(|point| neighbors(*point));
    let result = graph
        .search_first(
            [start],
            Goal(goal),
            SearchOptions {
                max_depth: Some(max_depth),
                ..Default::default()
            },
        )
        .map_err(GraphError::new)?;
    Ok(result
        .path
        .map(|path| path.nodes.into_iter().map(|node| *node.payload).collect()))
}

struct Goal(Point);

impl Kernel for Goal {
    type Node = Point;
    type Edge = ();
    type State = ();
    type Error = GraphError;

    fn initial_state(&self, _: &StartCtx<'_, Point, ()>) -> Result<(), Self::Error> {
        Ok(())
    }

    fn transition(
        &self,
        cx: &EdgeCtx<'_, '_, Point, (), ()>,
    ) -> Result<Transition<()>, Self::Error> {
        Ok(if *cx.dest()? == self.0 {
            Transition::Complete(())
        } else {
            Transition::Continue(())
        })
    }
}
