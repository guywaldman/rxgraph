use std::cell::Cell;

use std::result::Result;

#[path = "infinite_graph/grid.rs"]
mod grid;

fn main() -> Result<(), rxgraph::GraphError> {
    let start = (1_000_000, 1_000_000);
    let goal = (start.0 + 2, start.1 + 1);
    let wall = (start.0 + 1, start.1);
    let expanded = Cell::new(0);

    // The grid extends east and north. This rule runs only for expanded nodes.
    let path = grid::find_path(start, goal, 6, |(x, y)| {
        expanded.set(expanded.get() + 1);
        Ok([(x + 1, y), (x, y + 1)]
            .into_iter()
            .filter(|&point| point != wall)
            .collect())
    })?;

    let expected = [start, (start.0, goal.1), (wall.0, goal.1), goal];
    assert_eq!(path.as_deref(), Some(expected.as_slice()));
    assert_eq!(expanded.get(), 3);
    println!("{expected:?} ({} neighbor queries)", expanded.get());
    Ok(())
}
