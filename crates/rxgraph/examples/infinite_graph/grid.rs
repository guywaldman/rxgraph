//! An implicit graph over grid coordinates, shared by the Rust and Python demos.

use std::{cell::RefCell, collections::HashMap};

use anyhow::Result;
use bumpalo::Bump;
use rxgraph::{
    EdgeId, NodeId, SearchOptions, Transition,
    native::{self, GraphStore, OutgoingEdge},
};

pub(super) type Point = (i64, i64);

/// Returns the shortest route within the depth limit, if one exists.
pub(super) fn find_path(
    start: Point,
    goal: Point,
    max_depth: usize,
    neighbors: impl Fn(Point) -> Result<Vec<Point>>,
) -> Result<Option<Vec<Point>>> {
    if start == goal {
        return Ok(Some(vec![start]));
    }
    let arena = Bump::new();
    let mut rows = Rows::default();
    let start_id = rows.intern(&arena, start)?;
    let grid = Grid {
        arena: &arena,
        neighbors,
        rows: RefCell::new(rows),
    };
    let options = SearchOptions {
        max_depth: Some(max_depth),
        ..SearchOptions::new([u64::from(start_id)])
    };
    let result = native::search_first(&grid, Goal(goal), options)?;
    Ok(result
        .path
        .map(|path| path.nodes.into_iter().map(|node| *node.payload).collect()))
}

struct Grid<'a, F> {
    arena: &'a Bump,
    neighbors: F,
    rows: RefCell<Rows<'a>>,
}

#[derive(Default)]
struct Rows<'a> {
    ids: HashMap<Point, NodeId>,
    nodes: Vec<NodeRow<'a>>,
    next_edge: u64,
}

struct NodeRow<'a> {
    point: &'a Point,
    outgoing: Option<&'a [OutgoingEdge]>,
}

impl<'a> Rows<'a> {
    fn intern(&mut self, arena: &'a Bump, point: Point) -> Result<NodeId> {
        if let Some(&id) = self.ids.get(&point) {
            return Ok(id);
        }
        let id = NodeId::try_from(self.nodes.len())?;
        self.nodes.push(NodeRow {
            point: arena.alloc(point),
            outgoing: None,
        });
        self.ids.insert(point, id);
        Ok(id)
    }
}

impl<F: Fn(Point) -> Result<Vec<Point>>> GraphStore for Grid<'_, F> {
    type Node = Point;
    type Edge = ();

    fn node(&self, id: NodeId) -> Result<&Point> {
        Ok(self.rows.borrow().nodes[id as usize].point)
    }

    fn edge(&self, _: EdgeId) -> Result<&()> {
        Ok(&())
    }

    fn outgoing(&self, src: NodeId) -> Result<&[OutgoingEdge]> {
        if let Some(edges) = self.rows.borrow().nodes[src as usize].outgoing {
            return Ok(edges);
        }

        let points = (self.neighbors)(*self.node(src)?)?;
        let mut rows = self.rows.borrow_mut();
        let mut outgoing = Vec::with_capacity(points.len());
        for point in points {
            let dest = rows.intern(self.arena, point)?;
            let edge = EdgeId::try_from(rows.next_edge)?;
            rows.next_edge += 1;
            outgoing.push(OutgoingEdge { edge, dest });
        }
        // GraphStore borrows these rows, so keep them stable until search ends.
        let edges = self.arena.alloc_slice_copy(&outgoing);
        rows.nodes[src as usize].outgoing = Some(edges);
        Ok(edges)
    }
}

struct Goal(Point);

impl native::Kernel for Goal {
    type Node = Point;
    type Edge = ();
    type State = ();

    fn initial_state(&self, _: &native::StartCtx<'_, Point, ()>) -> Result<()> {
        Ok(())
    }

    fn transition(&self, cx: &native::EdgeCtx<'_, '_, Point, (), ()>) -> Result<Transition<()>> {
        Ok(if *cx.dest()? == self.0 {
            Transition::Complete(())
        } else {
            Transition::Continue(())
        })
    }
}
