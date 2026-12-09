#[path = "../benches/memory_snapshot.rs"]
mod memory_snapshot;

#[test]
fn linux_status_is_parsed_and_requires_both_fields() {
    let sample =
        memory_snapshot::linux_memory("Name:\ttest\nVmHWM:\t42 kB\nVmRSS:\t24 kB\n").unwrap();
    assert_eq!((sample.rss, sample.peak), (24 * 1024, 42 * 1024));
    assert!(memory_snapshot::linux_memory("VmRSS: 24 kB\n").is_err());
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn native_rss_snapshot_is_nonzero() {
    let sample = memory_snapshot::memory().unwrap();
    assert!(sample.rss > 0 && sample.peak >= sample.rss);
}
