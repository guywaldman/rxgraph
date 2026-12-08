use anyhow::{Result, ensure};
use std::env;

pub struct Scenario {
    pub n: usize,
    pub operation: String,
    pub shape: String,
    pub offsets: &'static [usize],
    pub edges: Vec<(u32, u32)>,
}

impl Scenario {
    pub fn from_env() -> Result<Self> {
        let operation = env::var("RXGRAPH_MEMORY_OPERATION")?;
        let shape = env::var("RXGRAPH_BENCH_SHAPE").unwrap_or_else(|_| "branching".into());
        let n: usize = env::var("RXGRAPH_PETGRAPH_NODES")?.parse()?;
        let offsets: &[usize] = match shape.as_str() {
            "chain" => &[1],
            "branching" => &[1, 7, 97, 997],
            _ => anyhow::bail!("unknown graph shape {shape}"),
        };
        ensure!(
            (2..u32::MAX as usize).contains(&n),
            "node count must be in 2..u32::MAX"
        );
        ensure!(matches!(
            operation.as_str(),
            "build" | "bfs" | "dfs" | "shortest"
        ));
        let count = offsets
            .iter()
            .try_fold(0_usize, |sum, &offset| {
                sum.checked_add(n.saturating_sub(offset))
            })
            .ok_or_else(|| anyhow::anyhow!("edge count overflow"))?;
        ensure!(
            count < u32::MAX as usize,
            "edge count must fit the Petgraph index type"
        );
        let mut edges = Vec::with_capacity(count);
        for src in 0..n {
            for &offset in offsets {
                if src + offset < n {
                    edges.push((src as u32, (src + offset) as u32));
                }
            }
        }
        Ok(Self {
            n,
            operation,
            shape,
            offsets,
            edges,
        })
    }

    pub fn validate_path(&self, path: impl IntoIterator<Item = usize>) -> Result<usize> {
        let mut nodes = path.into_iter();
        ensure!(nodes.next() == Some(0), "path does not start at node 0");
        let mut previous = 0;
        let mut count = 1;
        for node in nodes {
            ensure!(
                node < self.n && node > previous && self.offsets.contains(&(node - previous)),
                "invalid path edge"
            );
            previous = node;
            count += 1;
        }
        ensure!(previous == self.n - 1, "path does not reach the target");
        Ok(count)
    }

    pub fn report(&self, library: &str, build: f64, elapsed: f64, count: usize) -> Result<()> {
        if self.operation != "shortest" {
            ensure!(count == self.n, "unexpected node count");
        }
        println!(
            "{}",
            serde_json::json!({"library":library,"operation":self.operation,"shape":self.shape,"nodes":self.n,"edges":self.edges.len(),"build_seconds":build,"search_seconds":elapsed,"result_count":count})
        );
        Ok(())
    }
}
