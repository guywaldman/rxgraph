use std::{borrow::Cow, error::Error, fmt, result::Result};

use rxgraph::{
    EdgeCtx, Graph, Kernel, NodeIndex, SearchError, SearchOptions, StartCtx, TargetCtx,
    TargetOptions, Transition, native,
};

#[derive(Debug, PartialEq)]
enum Failure {
    Start,
    Edge,
    Targets,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl Error for Failure {}

struct FailingKernel(Failure);

impl Kernel for FailingKernel {
    type Node = ();
    type Edge = ();
    type State = ();
    type Error = Failure;

    fn initial_state(&self, _: &StartCtx<'_, (), ()>) -> Result<(), Failure> {
        if self.0 == Failure::Start {
            Err(Failure::Start)
        } else {
            Ok(())
        }
    }

    fn transition(&self, _: &EdgeCtx<'_, '_, (), (), ()>) -> Result<Transition<()>, Failure> {
        Err(Failure::Edge)
    }

    fn possible_targets<'a>(
        &'a self,
        _: &TargetCtx<'a, (), (), ()>,
    ) -> Result<Option<Cow<'a, [NodeIndex]>>, Failure> {
        if self.0 == Failure::Targets {
            Err(Failure::Targets)
        } else {
            Ok(None)
        }
    }
}

#[test]
fn typed_kernel_errors_survive_eager_parallel_and_streaming_searches() -> Result<(), Box<dyn Error>>
{
    let graph = Graph::from_parts([(0_u64, ()), (1, ())], [(0, 0, 1, ())])?;
    for parallel in [false, true] {
        let options = SearchOptions {
            parallel,
            ..SearchOptions::new([0_u64])
        };
        assert!(matches!(
            graph.search(FailingKernel(Failure::Start), options.clone()),
            Err(SearchError::Kernel(Failure::Start))
        ));
        assert!(matches!(
            graph.search(FailingKernel(Failure::Edge), options.clone()),
            Err(SearchError::Kernel(Failure::Edge))
        ));
        let mut stream = graph.search_batches(FailingKernel(Failure::Edge), options, 4)?;
        assert!(matches!(
            stream.next(),
            Some(Err(SearchError::Kernel(Failure::Edge)))
        ));
        assert!(stream.next().is_none());
    }
    assert!(matches!(
        native::search(
            &graph,
            FailingKernel(Failure::Edge),
            SearchOptions::new([0_u64])
        ),
        Err(SearchError::Kernel(Failure::Edge))
    ));
    let options = SearchOptions::new([0_u64]).with_optimizations(TargetOptions::default());
    assert!(matches!(
        graph.search(FailingKernel(Failure::Targets), options.clone()),
        Err(SearchError::Kernel(Failure::Targets))
    ));
    let mut stream = graph.search_batches(FailingKernel(Failure::Targets), options, 1)?;
    assert!(matches!(
        stream.next(),
        Some(Err(SearchError::Kernel(Failure::Targets)))
    ));
    Ok(())
}

#[test]
fn graph_errors_preserve_source_and_do_not_become_kernel_errors() {
    let err = rxgraph::GraphError::new(std::io::Error::other("store failed"));
    assert!(err.downcast_ref::<std::io::Error>().is_some());
    let graph = Graph::from_parts([(0_u64, ())], []).unwrap();
    let result = graph.search(FailingKernel(Failure::Edge), SearchOptions::new([99_u64]));
    assert!(matches!(result, Err(SearchError::Graph(_))));
    let err = Graph::from_parts([0_u64], [(0_u64, 0_u64, 1_u64)])
        .err()
        .unwrap();
    assert_eq!(err.kind(), rxgraph::GraphErrorKind::InvalidInput);
    assert_eq!(
        std::mem::size_of::<rxgraph::GraphError>(),
        std::mem::size_of::<usize>()
    );
}
