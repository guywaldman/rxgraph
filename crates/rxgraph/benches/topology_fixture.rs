use anyhow::{Context, Result, bail, ensure};
use std::env;

const OFFSETS: [usize; 4] = [1, 7, 97, 997];

pub struct Scenario {
    pub n: usize,
    pub operation: String,
    pub shape: String,
    pub order: String,
    pub incoming: bool,
    pub seed: u64,
    pub edges: Vec<(u32, u32)>,
}

impl Scenario {
    pub fn from_env() -> Result<Self> {
        let operation = env::var("RXGRAPH_MEMORY_OPERATION")?;
        let shape = env::var("RXGRAPH_BENCH_SHAPE").unwrap_or_else(|_| "branching".into());
        let order = env::var("RXGRAPH_BENCH_ORDER").unwrap_or_else(|_| "sorted".into());
        let incoming = env::var("RXGRAPH_BENCH_INCOMING").is_ok_and(|s| s == "1");
        let n: usize = env::var("RXGRAPH_PETGRAPH_NODES")?.parse()?;
        let seed: u64 = env::var("RXGRAPH_BENCH_SEED")
            .unwrap_or_else(|_| "20261208".into())
            .parse()?;
        Self::new(n, operation, shape, order, incoming, seed)
    }

    pub fn new(
        n: usize,
        operation: String,
        shape: String,
        order: String,
        incoming: bool,
        seed: u64,
    ) -> Result<Self> {
        ensure!((2..u32::MAX as usize).contains(&n), "invalid node count");
        ensure!(matches!(
            operation.as_str(),
            "build" | "bfs" | "dfs" | "shortest" | "stateful" | "stateful_dfs"
        ));
        ensure!(matches!(
            shape.as_str(),
            "chain" | "branching" | "cyclic" | "hub" | "disconnected"
        ));
        ensure!(matches!(order.as_str(), "sorted" | "shuffled"));
        ensure!(
            !operation.starts_with("stateful") || shape == "branching",
            "stateful requires branching"
        );
        let offsets: Vec<usize> =
            OFFSETS
                .into_iter()
                .map(|v| v % n)
                .filter(|v| *v != 0)
                .fold(Vec::new(), |mut a, v| {
                    if !a.contains(&v) {
                        a.push(v);
                    }
                    a
                });
        let edge_count = match shape.as_str() {
            "chain" => n - 1,
            "branching" => OFFSETS.iter().map(|v| n.saturating_sub(*v)).sum(),
            "cyclic" => n
                .checked_mul(offsets.len())
                .context("edge count overflow")?,
            "hub" => (n - 1).checked_mul(2).context("edge count overflow")?,
            "disconnected" => n - 2,
            _ => unreachable!(),
        };
        ensure!(
            edge_count < u32::MAX as usize,
            "edge count exceeds u32 capacity"
        );
        let mut edges = Vec::with_capacity(edge_count);
        let split = n / 2;
        for u in 0..n {
            match shape.as_str() {
                "chain" if u + 1 < n => edges.push((u as u32, (u + 1) as u32)),
                "branching" => {
                    for d in OFFSETS {
                        if u + d < n {
                            edges.push((u as u32, (u + d) as u32));
                        }
                    }
                }
                "cyclic" => {
                    for d in &offsets {
                        edges.push((u as u32, ((u + d) % n) as u32));
                    }
                }
                "hub" if u == 0 => {
                    for v in 1..n {
                        edges.push((0, v as u32));
                    }
                }
                "hub" => edges.push((u as u32, 0)),
                "disconnected" if u + 1 < n && u + 1 != split => {
                    edges.push((u as u32, (u + 1) as u32))
                }
                _ => {}
            }
        }
        ensure!(edges.len() == edge_count, "fixture edge count differs");
        if order == "shuffled" {
            let mut state = seed ^ 0x243f_6a88_85a3_08d3_u64;
            if state == 0 {
                state = 0x243f_6a88_85a3_08d3;
            }
            for i in (1..edges.len()).rev() {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let random = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
                edges.swap(i, (random % (i as u64 + 1)) as usize);
            }
        }
        Ok(Self {
            n,
            operation,
            shape,
            order,
            incoming,
            seed,
            edges,
        })
    }

    pub fn reachable(&self) -> usize {
        if self.shape == "disconnected" {
            self.n / 2
        } else {
            self.n
        }
    }

    pub fn contains_edge(&self, src: usize, dest: usize) -> bool {
        if src >= self.n || dest >= self.n {
            return false;
        }
        match self.shape.as_str() {
            "chain" => src + 1 == dest,
            "branching" => dest > src && OFFSETS.contains(&(dest - src)),
            "cyclic" => OFFSETS
                .into_iter()
                .any(|d| d % self.n != 0 && (src + d) % self.n == dest),
            "hub" => (src == 0 && dest > 0) || (src > 0 && dest == 0),
            "disconnected" => src + 1 == dest && dest != self.n / 2,
            _ => false,
        }
    }

    pub fn shortest_len(&self) -> Option<usize> {
        match self.shape.as_str() {
            "disconnected" => None,
            "chain" => Some(self.n),
            "hub" => Some(2),
            "branching" => {
                let mut distance = vec![u32::MAX; self.n];
                distance[0] = 0;
                for v in 1..self.n {
                    distance[v] = OFFSETS
                        .into_iter()
                        .filter(|&d| d <= v)
                        .map(|d| distance[v - d] + 1)
                        .min()
                        .unwrap();
                }
                Some(distance[self.n - 1] as usize + 1)
            }
            "cyclic" => {
                let mut dist = vec![u32::MAX; self.n];
                let mut queue = vec![0_usize];
                dist[0] = 0;
                let mut head = 0;
                while head < queue.len() {
                    let u = queue[head];
                    head += 1;
                    for d in OFFSETS {
                        let v = (u + d) % self.n;
                        if dist[v] == u32::MAX {
                            dist[v] = dist[u] + 1;
                            if v == self.n - 1 {
                                return Some(dist[v] as usize + 1);
                            }
                            queue.push(v);
                        }
                    }
                }
                None
            }
            _ => unreachable!(),
        }
    }

    pub fn validate_path(&self, path: &[usize], expected: Option<usize>) -> Result<()> {
        ensure!(expected == Some(path.len()), "wrong shortest-path length");
        ensure!(
            path.first() == Some(&0) && path.last() == Some(&(self.n - 1)),
            "invalid path endpoints"
        );
        for pair in path.windows(2) {
            if !self.contains_edge(pair[0], pair[1]) {
                bail!("invalid path edge");
            }
        }
        Ok(())
    }
}
