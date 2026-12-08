"""Run a benchmark in a fresh process and record its peak RSS."""

import json
import os
import platform
import subprocess
import tempfile


def execute(binary, root, env, label, *, rss_key="peak_rss_bytes", normalize_rss=True):
    with (
        tempfile.TemporaryFile(mode="w+") as stdout,
        tempfile.TemporaryFile(mode="w+") as stderr,
    ):
        child = subprocess.Popen(
            [str(binary)], cwd=root, env=env, stdout=stdout, stderr=stderr
        )
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        stdout.seek(0)
        stderr.seek(0)
        if child.returncode:
            raise RuntimeError(f"{label}: {stderr.read()}")
        result = json.loads(stdout.read())
        rss = usage.ru_maxrss
        if normalize_rss and platform.system() != "Darwin":
            rss *= 1024
        result[rss_key] = rss
        return result
