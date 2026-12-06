use std::{error::Error as StdError, fmt};

/// An error produced by graph construction, storage, or traversal.
#[derive(Debug)]
pub struct GraphError(Box<GraphErrorData>);

#[derive(Debug)]
struct GraphErrorData {
    inner: anyhow::Error,
    invalid_input: bool,
}

/// Broad categories callers can handle without inspecting error messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GraphErrorKind {
    /// Graph construction rejected node or edge identities.
    InvalidInput,
    /// A search exceeded its configured time limit.
    Timeout,
    /// An error without a more specific classification, including storage errors.
    Other,
}

impl GraphError {
    /// Wrap an underlying error, retaining it as a source.
    pub fn new(error: impl StdError + Send + Sync + 'static) -> Self {
        Self::from(anyhow::Error::new(error))
    }

    /// Construct an error from a message.
    pub fn message(message: impl fmt::Display) -> Self {
        Self::from(anyhow::Error::msg(message.to_string()))
    }

    pub(crate) fn invalid_input(error: anyhow::Error) -> Self {
        Self(Box::new(GraphErrorData {
            inner: error,
            invalid_input: true,
        }))
    }

    /// Classify failures that have a stable, actionable category.
    pub fn kind(&self) -> GraphErrorKind {
        if self.is::<crate::SearchTimeout>() {
            GraphErrorKind::Timeout
        } else if self.0.invalid_input {
            GraphErrorKind::InvalidInput
        } else {
            GraphErrorKind::Other
        }
    }

    /// Whether the error or its context represents a search timeout.
    pub fn is_timeout(&self) -> bool {
        self.is::<crate::SearchTimeout>()
    }

    /// Whether an error of this type occurs in the source chain.
    pub fn is<E: StdError + Send + Sync + 'static>(&self) -> bool {
        self.downcast_ref::<E>().is_some()
    }

    /// Find an underlying error in the error chain.
    pub fn downcast_ref<E: StdError + Send + Sync + 'static>(&self) -> Option<&E> {
        self.0
            .inner
            .downcast_ref()
            .or_else(|| self.0.inner.chain().find_map(|cause| cause.downcast_ref()))
    }
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0.inner, f)
    }
}

impl StdError for GraphError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(self.0.inner.as_ref())
    }
}

impl From<anyhow::Error> for GraphError {
    fn from(error: anyhow::Error) -> Self {
        let invalid_input = error
            .chain()
            .filter_map(|cause| cause.downcast_ref::<Self>())
            .any(|cause| cause.0.invalid_input);
        Self(Box::new(GraphErrorData {
            inner: error,
            invalid_input,
        }))
    }
}

/// A graph failure or the original error returned by a kernel.
#[derive(Debug)]
pub enum SearchError<E> {
    /// Graph, storage, or traversal failure.
    Graph(GraphError),
    /// The concrete error returned by the kernel.
    Kernel(E),
}

impl<E: fmt::Display> fmt::Display for SearchError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(e) => e.fmt(f),
            Self::Kernel(e) => e.fmt(f),
        }
    }
}
impl<E: StdError + 'static> StdError for SearchError<E> {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Graph(e) => Some(e),
            Self::Kernel(e) => Some(e),
        }
    }
}

#[derive(Debug)]
pub(crate) struct KernelError<E>(pub E);
impl<E: fmt::Display> fmt::Display for KernelError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
impl<E: StdError + 'static> StdError for KernelError<E> {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(&self.0)
    }
}

pub(crate) fn search_error<E: StdError + Send + Sync + 'static>(
    error: anyhow::Error,
) -> SearchError<E> {
    match error.downcast::<KernelError<E>>() {
        Ok(error) => SearchError::Kernel(error.0),
        Err(error) => SearchError::Graph(GraphError::from(error)),
    }
}
