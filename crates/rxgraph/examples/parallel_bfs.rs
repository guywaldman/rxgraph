use rxgraph::{
    EdgeCtx, Graph, GraphId, Kernel, SearchOptions, StartCtx, Transition, TraversalStrategy,
};
use std::result::Result;

struct Station {
    metadata: StationMetadata,
}

struct StationMetadata {
    step_free: bool,
    open: bool,
}

struct Route {
    cost: Cost,
    metadata: RouteMetadata,
}

struct RouteMetadata {
    step_free: bool,
    operator: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cost {
    minutes: u32,
    fare_cents: u32,
}

struct TripKernel {
    destination: usize,
    limit: Cost,
}

impl Kernel for TripKernel {
    type Node = Station;
    type Edge = Route;
    type State = Cost;
    type Error = rxgraph::GraphError;

    fn initial_state(&self, _: &StartCtx<'_, Station, Route>) -> Result<Cost, Self::Error> {
        Ok(Cost {
            minutes: 0,
            fare_cents: 0,
        })
    }

    fn transition(
        &self,
        cx: &EdgeCtx<'_, '_, Station, Route, Cost>,
    ) -> Result<Transition<Cost>, Self::Error> {
        let station = &cx.dest()?.metadata;
        let route = cx.edge()?;
        let spent = Cost {
            minutes: cx.state().minutes + route.cost.minutes,
            fare_cents: cx.state().fare_cents + route.cost.fare_cents,
        };

        if !station.open
            || !station.step_free
            || !route.metadata.step_free
            || route.metadata.operator != "metro"
            || spent.minutes > self.limit.minutes
            || spent.fare_cents > self.limit.fare_cents
        {
            return Ok(Transition::Reject);
        }

        Ok(if cx.dest_id() == GraphId(self.destination) {
            Transition::Complete(spent)
        } else {
            Transition::Continue(spent)
        })
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = 0_usize;
    let destination = 1_usize;
    let hub_count = 10_000;
    let hubs = (0..hub_count).map(|index| 2 + index);

    let stations = [start, destination]
        .into_iter()
        .chain(hubs.clone())
        .map(|id| Station {
            metadata: StationMetadata {
                step_free: id != 3,
                open: id != 4,
            },
        });

    // A wide frontier lets this fixture exercise parallel work.
    let routes = hubs.enumerate().flat_map(|(index, hub)| {
        [
            (
                start,
                hub,
                Route {
                    cost: Cost {
                        minutes: 8,
                        fare_cents: 200,
                    },
                    metadata: RouteMetadata {
                        step_free: true,
                        operator: "metro",
                    },
                },
            ),
            (
                hub,
                destination,
                Route {
                    cost: Cost {
                        minutes: if index == 5 { 30 } else { 12 },
                        fare_cents: if index <= 5 { 250 } else { 600 },
                    },
                    metadata: RouteMetadata {
                        step_free: index != 3,
                        operator: if index == 4 { "regional" } else { "metro" },
                    },
                },
            ),
        ]
    });

    let graph = Graph::from_parts(stations, routes)?;
    let kernel = TripKernel {
        destination,
        limit: Cost {
            minutes: 25,
            fare_cents: 500,
        },
    };
    let result = graph.search(
        kernel,
        SearchOptions {
            strategy: TraversalStrategy::BreadthFirst,
            parallel: true,
            max_depth: Some(2),
            ..SearchOptions::new([start])
        },
    )?;

    assert!(result.stats.parallel_edges > 0);
    assert_eq!(result.paths.len(), 1);
    let path = &result.paths[0];
    let nodes: Vec<_> = path.nodes.iter().map(|node| node.id).collect();
    assert_eq!(nodes, [start, 2, destination].map(GraphId));
    assert_eq!(
        path.state,
        Cost {
            minutes: 20,
            fare_cents: 450,
        }
    );
    println!(
        "{:?} in {} min for {} cents ({} edges evaluated in parallel)",
        nodes, path.state.minutes, path.state.fare_cents, result.stats.parallel_edges,
    );
    Ok(())
}
