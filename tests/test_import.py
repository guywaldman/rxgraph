def test_rxgraph_imports() -> None:
    import rxgraph as rxg

    assert rxg.BidirectionalGraph is not None
    assert rxg.Graph is not None
    assert not hasattr(rxg, "Kernel")
    assert not hasattr(rxg, "col")
    assert not hasattr(rxg, "lit")
    assert rxg.rayon_thread_count() >= 1
