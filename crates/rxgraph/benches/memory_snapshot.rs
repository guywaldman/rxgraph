#[cfg(any(target_os = "linux", test))]
use anyhow::Context;
use anyhow::Result;
#[cfg(target_os = "macos")]
use anyhow::ensure;

#[derive(Clone, Copy)]
pub struct Memory {
    pub rss: u64,
    pub peak: u64,
}

#[cfg(target_os = "macos")]
pub fn memory() -> Result<Memory> {
    #[repr(C)]
    #[derive(Default)]
    struct TimeValue {
        seconds: i32,
        microseconds: i32,
    }
    #[repr(C, packed(4))]
    #[derive(Default)]
    struct TaskInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: TimeValue,
        system_time: TimeValue,
        policy: i32,
        suspend_count: i32,
    }
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn task_info(task: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
    }
    let mut info = TaskInfo::default();
    let mut count = (std::mem::size_of::<TaskInfo>() / std::mem::size_of::<u32>()) as u32;
    // SAFETY: The buffer and count match MACH_TASK_BASIC_INFO; the call only writes to info.
    let status = unsafe { task_info(mach_task_self_, 20, (&raw mut info).cast(), &mut count) };
    ensure!(status == 0, "task_info failed: {status}");
    Ok(Memory {
        rss: info.resident_size,
        peak: info.resident_size_max,
    })
}

#[cfg(any(target_os = "linux", test))]
#[cfg_attr(all(test, not(target_os = "linux")), allow(dead_code))]
pub(crate) fn linux_memory(status: &str) -> Result<Memory> {
    let value = |name: &str| -> Result<u64> {
        let line = status
            .lines()
            .find(|s| s.starts_with(name))
            .with_context(|| format!("missing {name}"))?;
        let kb: u64 = line
            .split_whitespace()
            .nth(1)
            .context("missing RSS value")?
            .parse()?;
        Ok(kb * 1024)
    };
    Ok(Memory {
        rss: value("VmRSS:")?,
        peak: value("VmHWM:")?,
    })
}

#[cfg(target_os = "linux")]
pub fn memory() -> Result<Memory> {
    let status = std::fs::read_to_string("/proc/self/status").context("read /proc/self/status")?;
    linux_memory(&status)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn memory() -> Result<Memory> {
    anyhow::bail!("memory measurements require macOS or Linux")
}
