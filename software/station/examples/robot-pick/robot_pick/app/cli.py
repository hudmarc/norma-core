"""robot_pick command line. P0: `doctor` (read-only checks) and `viz-hello` (Rerun smoke test).

Nothing here moves the arm. Motion commands arrive in P1, behind arm/safety.py and a --real flag.
"""
from __future__ import annotations

import argparse
import json
import socket
import time
import urllib.error
import urllib.request

from robot_pick import load_config


def _get_json(url: str, timeout: float = 3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def doctor(cfg: dict) -> int:
    """Print what is reachable. Returns the number of failed checks."""
    failed = 0

    def report(name: str, ok: bool, detail: str) -> None:
        nonlocal failed
        failed += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")

    host, port = "127.0.0.1", int(cfg["station"]["url"].rsplit(":", 1)[1].split("/")[0])
    try:
        socket.create_connection((host, port), timeout=2).close()
        report("station", True, f"listening on {host}:{port}")
    except OSError as e:
        report("station", False, f"{host}:{port} {e}")

    api = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1")
    try:
        t0 = time.perf_counter()
        arms = _get_json(f"{api}/arms")
        ms = (time.perf_counter() - t0) * 1000
        arm = next((a for a in arms if a["id"] == cfg["arm_api"]["arm_id"]), None)
        if arm is None:
            report("arm", False, f"{cfg['arm_api']['arm_id']} not in {[a['id'] for a in arms]}")
        else:
            p = (arm.get("pose") or {}).get("position") or {}
            pos = ", ".join(f"{k}={v * 100:.1f}cm" for k, v in p.items()) or "unknown"
            report("arm", arm["calibrated"], f"{arm['id']} role={arm['role']} calibrated={arm['calibrated']} "
                                             f"torque={arm['torque_enabled']} tool at {pos} ({ms:.0f} ms)")
        cams = _get_json(f"{api}/cameras")
        report("station cameras", bool(cams), ", ".join(f"{c['name']} {c['width']}x{c['height']}" for c in cams) or "none")
    except (urllib.error.URLError, OSError) as e:
        report("arm API", False, f"{api}: {e}")

    try:
        import torch  # optional at P0
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        report("torch", True, f"{torch.__version__} device={dev}")
    except ImportError:
        print("[skip] torch: not installed in this environment (perception extra, P2)")
    return failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="robot_pick", description="Language-driven zero-shot pick with the ElRobot.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="read-only checks: station, arm API, arm calibration, cameras, torch")
    v = sub.add_parser("viz-hello", help="log a base frame, table grid and reach arc to Rerun")
    g = v.add_mutually_exclusive_group()
    g.add_argument("--save", metavar="FILE.rrd", help="write a recording instead of opening the viewer")
    g.add_argument("--spawn", action="store_true", help="open the Rerun viewer (default)")
    args = ap.parse_args(argv)
    cfg = load_config()

    if args.cmd == "doctor":
        return 1 if doctor(cfg) else 0
    if args.cmd == "viz-hello":
        from robot_pick.app import viz

        viz.init(cfg["viz"]["rerun_app_id"], spawn=not args.save, save=args.save)
        n = viz.hello()
        print(f"logged {n} table points" + (f" to {args.save}" if args.save else " to the Rerun viewer"))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
