"""Hand-eye check without moving the arm: where does the ChArUco board (lying on the table) come out in BASE?

    uv run --project software/station/examples/robot-pick python tools/motion/handeye_check.py \
        [--old-stereo FILE] [--frames 5] [--write-corrected OUT.npz]

For each candidate T_tool_cam (the current calib/hand_eye.npz, and the same carried over to the current
calib/stereo.npz rectification when --old-stereo names the stereo file it was solved with) it prints the board
corners' height above the table in BASE (should be ~0-2 mm: paper/card on the table), the plane tilt, and the
board centre. Reads the arm pose from the arm API (GET only) and the cameras; sends nothing to the arm.

Carrying over: rectification only rotates the left camera about its centre (p_rect = R1 p_raw), so
T_tool_rect_new = T_tool_rect_old @ rot(R1_old @ R1_new^T).
"""
from __future__ import annotations

import argparse
import math
import sys

import cv2
import numpy as np

from robot_pick import load_config
from robot_pick.arm.driver import RealArm
from robot_pick.perception import hand_eye as he
from robot_pick.perception.camera import StereoCamera
from robot_pick.perception.stereo_calib import Rectifier


def board_in_cam(L, rect: Rectifier, spec) -> tuple[np.ndarray, int] | None:
    found = he.detect(L, spec)
    if found is None or len(found.ids) < 12:
        return None
    obj = he.board_points(found.squares, spec.square_mm, found.ids, found.legacy, spec.dictionary)
    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), found.corners.astype(np.float64), rect.K, None)
    if not ok:
        return None
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T, obj, len(found.ids)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old-stereo", default=None, help="the stereo.npz the current hand_eye.npz was solved with")
    p.add_argument("--frames", type=int, default=5)
    p.add_argument("--write-corrected", default=None, help="save the carried-over T_tool_cam here (not over calib/)")
    a = p.parse_args()
    cfg = load_config()
    spec = he.BoardSpec.from_config(cfg)
    rect = Rectifier.load()
    T_old = he.load_T_tool_cam()
    cands = {"current hand_eye.npz": T_old}
    if a.old_stereo:
        R1_old = np.load(a.old_stereo, allow_pickle=False)["R1"]
        C = np.eye(4)
        C[:3, :3] = R1_old @ rect.R1.T
        cands["carried over to the new stereo"] = T_old @ C
        print(f"rectification change: {math.degrees(math.acos((np.trace(C[:3, :3]) - 1) / 2)):.2f} deg")
        if a.write_corrected:
            np.savez(a.write_corrected, T_tool_cam=cands["carried over to the new stereo"], R1_from=R1_old, R1_to=rect.R1)
            print(f"wrote {a.write_corrected}")
    api, arm_id = cfg["arm_api"]["url"].replace("localhost", "127.0.0.1"), cfg["arm_api"]["arm_id"]
    arm = RealArm(api, arm_id)
    cam = StereoCamera.from_config(cfg)
    rows = {k: [] for k in cands}
    seen = 0
    for _ in range(a.frames):
        A, B, _t = cam.read()
        L, _R = rect.rectify(A, B)
        r = board_in_cam(L, rect, spec)
        T_base_tool = arm.state().tcp
        if r is None:
            continue
        T_cam_board, obj, n = r
        seen += 1
        for k, T_tool_cam in cands.items():
            P = (T_base_tool @ T_tool_cam @ T_cam_board @ np.c_[obj, np.ones(len(obj))].T)[:3].T
            n_z = (T_base_tool @ T_tool_cam @ T_cam_board)[:3, 2]
            tilt = math.degrees(math.acos(min(1.0, abs(n_z[2]))))
            rows[k].append((P[:, 2].mean() * 1000, P[:, 2].std() * 1000, tilt, P.mean(0) * 100, n))
    if not seen:
        print("board not seen from the current pose: put it in the cameras' view (or move to a view pose)")
        return 2
    print(f"board seen in {seen}/{a.frames} frames ({rows[next(iter(rows))][0][4]} corners)")
    for k, rs in rows.items():
        z = np.mean([r[0] for r in rs]); sd = np.mean([r[1] for r in rs]); tilt = np.mean([r[2] for r in rs])
        c = np.mean([r[3] for r in rs], axis=0)
        print(f"  {k:<32} board height {z:+6.1f} mm (corner spread {sd:4.1f} mm), plane tilt {tilt:4.1f} deg, "
              f"centre ({c[0]:.1f}, {c[1]:.1f}) cm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
