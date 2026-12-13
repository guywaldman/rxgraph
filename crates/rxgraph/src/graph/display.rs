//! DOT and Mermaid rendering for graph payloads.

use super::{Edge, Graph, Node};
use std::fmt;

/// A Graphviz DOT representation of a graph.
pub struct Dot(String);

impl fmt::Display for Dot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl fmt::Debug for Dot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// A Mermaid flowchart representation of a graph.
pub struct Mermaid(String);

impl fmt::Display for Mermaid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl fmt::Debug for Mermaid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

pub(crate) fn default_label(id: usize, payload: Option<String>) -> String {
    match payload {
        Some(payload) => format!("{id}: {payload}"),
        None => id.to_string(),
    }
}

fn escape_label(label: &str, mermaid: bool) -> String {
    let mut escaped = String::with_capacity(label.len());
    for ch in label.chars() {
        match (mermaid, ch) {
            (false, '\\') => escaped.push_str("\\\\"),
            (false, '"') => escaped.push_str("\\\""),
            (false, '\n') => escaped.push_str("\\n"),
            (false, '\r') => escaped.push_str("\\r"),
            (true, '\\') => escaped.push_str("#92;"),
            (true, '#') => escaped.push_str("#35;"),
            (true, '&') => escaped.push_str("#38;"),
            (true, '"') => escaped.push_str("#quot;"),
            (true, '<') => escaped.push_str("#60;"),
            (true, '>') => escaped.push_str("#62;"),
            (true, '|') => escaped.push_str("#124;"),
            (true, '\n') => escaped.push_str("<br/>"),
            (true, '\r') => escaped.push_str("#13;"),
            (_, ch) => escaped.push(ch),
        }
    }
    escaped
}

fn render<N, E>(
    nodes: impl Iterator<Item = Result<Node<N>, crate::GraphError>>,
    edges: impl Iterator<Item = Result<Edge<E>, crate::GraphError>>,
    mut node_label: impl FnMut(&Node<N>) -> String,
    mut edge_label: impl FnMut(&Edge<E>) -> String,
    mermaid: bool,
) -> Result<String, crate::GraphError> {
    use std::fmt::Write;
    let mut output = String::from(if mermaid {
        "flowchart TD\n"
    } else {
        "digraph {\n"
    });
    for node in nodes {
        let node = node?;
        let label = escape_label(&node_label(&node), mermaid);
        if mermaid {
            writeln!(output, "    n{}[\"{label}\"]", node.id.0).unwrap();
        } else {
            writeln!(output, "    n{} [label=\"{label}\"];", node.id.0).unwrap();
        }
    }
    for edge in edges {
        let edge = edge?;
        let label = escape_label(&edge_label(&edge), mermaid);
        if mermaid {
            writeln!(
                output,
                "    n{} -- \"{label}\" --> n{}",
                edge.source.0, edge.destination.0
            )
            .unwrap();
        } else {
            writeln!(
                output,
                "    n{} -> n{} [label=\"{label}\"];",
                edge.source.0, edge.destination.0
            )
            .unwrap();
        }
    }
    if !mermaid {
        output.push_str("}\n");
    }
    Ok(output)
}

pub(crate) fn render_dot<N, E>(
    nodes: impl Iterator<Item = Result<Node<N>, crate::GraphError>>,
    edges: impl Iterator<Item = Result<Edge<E>, crate::GraphError>>,
    node_label: impl FnMut(&Node<N>) -> String,
    edge_label: impl FnMut(&Edge<E>) -> String,
) -> Result<Dot, crate::GraphError> {
    render(nodes, edges, node_label, edge_label, false).map(Dot)
}

pub(crate) fn render_mermaid<N, E>(
    nodes: impl Iterator<Item = Result<Node<N>, crate::GraphError>>,
    edges: impl Iterator<Item = Result<Edge<E>, crate::GraphError>>,
    node_label: impl FnMut(&Node<N>) -> String,
    edge_label: impl FnMut(&Edge<E>) -> String,
) -> Result<Mermaid, crate::GraphError> {
    render(nodes, edges, node_label, edge_label, true).map(Mermaid)
}

impl Graph {
    /// Render DOT labels with IDs and Arrow payloads.
    pub fn dot(&self) -> Result<Dot, crate::GraphError> {
        self.dot_with(
            |node| {
                default_label(
                    node.id.0,
                    (!node.payload.schema().fields().is_empty())
                        .then(|| format!("{:?}", node.payload)),
                )
            },
            |edge| {
                default_label(
                    edge.id.0,
                    (!edge.payload.schema().fields().is_empty())
                        .then(|| format!("{:?}", edge.payload)),
                )
            },
        )
    }

    /// Render DOT using caller-provided node and edge labels.
    pub fn dot_with(
        &self,
        node_label: impl FnMut(&Node<crate::ArrowRow<'_>>) -> String,
        edge_label: impl FnMut(&Edge<crate::ArrowRow<'_>>) -> String,
    ) -> Result<Dot, crate::GraphError> {
        render_dot(
            self.nodes().map(Ok),
            self.edges().map(Ok),
            node_label,
            edge_label,
        )
    }

    /// Render a Mermaid flowchart with IDs and Arrow payloads.
    pub fn mermaid(&self) -> Result<Mermaid, crate::GraphError> {
        self.mermaid_with(
            |node| {
                default_label(
                    node.id.0,
                    (!node.payload.schema().fields().is_empty())
                        .then(|| format!("{:?}", node.payload)),
                )
            },
            |edge| {
                default_label(
                    edge.id.0,
                    (!edge.payload.schema().fields().is_empty())
                        .then(|| format!("{:?}", edge.payload)),
                )
            },
        )
    }

    /// Render a Mermaid flowchart using caller-provided node and edge labels.
    pub fn mermaid_with(
        &self,
        node_label: impl FnMut(&Node<crate::ArrowRow<'_>>) -> String,
        edge_label: impl FnMut(&Edge<crate::ArrowRow<'_>>) -> String,
    ) -> Result<Mermaid, crate::GraphError> {
        render_mermaid(
            self.nodes().map(Ok),
            self.edges().map(Ok),
            node_label,
            edge_label,
        )
    }
}
