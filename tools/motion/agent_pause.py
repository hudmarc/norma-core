"""Pause background agents' processes during a real arm attempt (operator's rule 2026-12-06 05:20).

    python3 tools/motion/agent_pause.py stop FLAGFILE ROOT [ROOT ...]   # while FLAGFILE exists: SIGSTOP + renice +15
    python3 tools/motion/agent_pause.py cont ROOT [ROOT ...]            # SIGCONT everything under the roots

A process belongs to an agent when its working directory or its command line is inside one of the ROOT folders (the
agents' git worktrees). The station, arm API and telemetry logger run from the main checkout and never match.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time


def matching(roots: list[str]) -> set[int]:
    me = {os.getpid(), os.getppid()}
    out: set[int] = set()
    cwd = subprocess.run(["lsof", "-d", "cwd", "-Fpn"], capture_output=True, text=True).stdout
    pid = None
    for line in cwd.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif line.startswith("n") and pid and any(line[1:].startswith(r) for r in roots):
            out.add(pid)
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    for line in ps.splitlines():
        p, _, cmd = line.strip().partition(" ")
        if "agent_pause" in cmd:
            continue
        if any(r in cmd for r in roots):
            out.add(int(p))
    return out - me


def main() -> int:
    mode = sys.argv[1]
    if mode == "stop":
        flag, roots = sys.argv[2], sys.argv[3:]
        stopped: set[int] = set()
        while os.path.exists(flag):
            for p in matching(roots) - stopped:
                try:
                    os.setpriority(os.PRIO_PROCESS, p, 15)
                    os.kill(p, signal.SIGSTOP)
                    stopped.add(p)
                except (ProcessLookupError, PermissionError):
                    pass
            time.sleep(1.0)
        for p in stopped:
            try:
                os.kill(p, signal.SIGCONT)
            except ProcessLookupError:
                pass
        print(f"paused {len(stopped)} processes; resumed")
        return 0
    roots = sys.argv[2:]
    n = 0
    for p in matching(roots):
        try:
            os.kill(p, signal.SIGCONT)
            n += 1
        except ProcessLookupError:
            pass
    print(f"SIGCONT to {n} processes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
