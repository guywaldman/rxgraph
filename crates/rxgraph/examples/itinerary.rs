use rxgraph::{EdgeCtx, Graph, GraphError, Kernel, NodeId, SearchOptions, StartCtx, Transition};

// Times are minutes from the start of the trip. Risk is an additive score.
struct Airport {
    name: &'static str,
    min_transfer: u64,
    arrival_fee: u64,
    risk: u64,
}

struct Flight {
    departure: u64,
    arrival: u64,
    fare: u64,
    risk: u64,
}

#[derive(Clone, Debug)]
struct Trip {
    elapsed: u64,
    cost: u64,
    risk: u64,
}

struct Itinerary {
    budget: u64,
    deadline: u64,
    max_risk: u64,
    destination: NodeId,
}

impl Kernel for Itinerary {
    type Node = Airport;
    type Edge = Flight;
    type State = Trip;
    type Error = GraphError;

    fn initial_state(&self, _: &StartCtx<'_, Airport, Flight>) -> Result<Trip, GraphError> {
        Ok(Trip {
            elapsed: 0,
            cost: 0,
            risk: 0,
        })
    }

    fn transition(
        &self,
        cx: &EdgeCtx<'_, '_, Airport, Flight, Trip>,
    ) -> Result<Transition<Trip>, GraphError> {
        let source = cx.src()?;
        let destination = cx.dest()?;
        let flight = cx.edge()?;
        let trip = cx.state();

        let cost = trip.cost + flight.fare + destination.arrival_fee;
        let risk = trip.risk + source.risk + flight.risk + destination.risk;
        if flight.departure < trip.elapsed + source.min_transfer
            || flight.arrival < flight.departure
            || flight.arrival > self.deadline
            || cost > self.budget
            || risk > self.max_risk
        {
            return Ok(Transition::Reject);
        }

        // Each leg incurs risk at departure, in flight, and on arrival.
        let next = Trip {
            elapsed: flight.arrival,
            cost,
            risk,
        };
        Ok(if cx.dest_id() == self.destination {
            Transition::Complete(next)
        } else {
            Transition::Continue(next)
        })
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let airports = [
        Airport {
            name: "Origin",
            min_transfer: 0,
            arrival_fee: 0,
            risk: 1,
        },
        Airport {
            name: "Bay",
            min_transfer: 15,
            arrival_fee: 5,
            risk: 2,
        },
        Airport {
            name: "Cedar",
            min_transfer: 20,
            arrival_fee: 10,
            risk: 3,
        },
        Airport {
            name: "Destination",
            min_transfer: 0,
            arrival_fee: 7,
            risk: 1,
        },
    ];
    let flights = [
        (
            0_usize,
            1_usize,
            Flight {
                departure: 10,
                arrival: 40,
                fare: 40,
                risk: 1,
            },
        ),
        (
            0_usize,
            2_usize,
            Flight {
                departure: 5,
                arrival: 30,
                fare: 20,
                risk: 3,
            },
        ),
        (
            1_usize,
            3_usize,
            Flight {
                departure: 60,
                arrival: 100,
                fare: 40,
                risk: 2,
            },
        ),
        (
            2_usize,
            3_usize,
            Flight {
                departure: 55,
                arrival: 110,
                fare: 30,
                risk: 1,
            },
        ),
        // Too soon after reaching Bay: 40 + 15 > 45.
        (
            1_usize,
            2_usize,
            Flight {
                departure: 45,
                arrival: 50,
                fare: 5,
                risk: 1,
            },
        ),
        // A cycle back to Origin; its other flights have already departed.
        (
            1_usize,
            0_usize,
            Flight {
                departure: 70,
                arrival: 80,
                fare: 5,
                risk: 1,
            },
        ),
        // Feasible connection, but the cumulative risk exceeds the limit.
        (
            1_usize,
            3_usize,
            Flight {
                departure: 62,
                arrival: 99,
                fare: 20,
                risk: 10,
            },
        ),
        // Direct, but over budget after the destination fee.
        (
            0_usize,
            3_usize,
            Flight {
                departure: 20,
                arrival: 90,
                fare: 120,
                risk: 1,
            },
        ),
    ];
    let graph = Graph::from_parts(airports, flights)?;
    let result = graph.search(
        Itinerary {
            budget: 100,
            deadline: 120,
            max_risk: 12,
            destination: NodeId(3),
        },
        SearchOptions {
            parallel: false,
            max_visits_per_node: 2,
            ..SearchOptions::new([NodeId(0)])
        },
    )?;

    let mut lines = result
        .paths
        .iter()
        .map(|path| {
            let names = path
                .nodes
                .iter()
                .map(|node| node.payload.name)
                .collect::<Vec<_>>()
                .join(" -> ");
            format!(
                "{names}: elapsed={} min, cost={}, risk={}",
                path.state.elapsed, path.state.cost, path.state.risk
            )
        })
        .collect::<Vec<_>>();
    lines.sort();
    for line in lines {
        println!("{line}");
    }
    Ok(())
}
