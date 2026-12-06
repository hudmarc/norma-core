"""Optional depth correction with the ChArUco board: flattens a table that the stereo depth bends.

Rectification removes the lens distortion the stereo calibration modelled (5 coefficients per camera,
or 8 with calib-solve --rational). What is left shows up as a disparity error that changes smoothly
across the image: lens distortion the model did not capture, and the stereo net's own bias (it runs on
a 320 px wide copy of a 1920 px frame). The table then comes out warped, with its edges bent up or
down. The board gives the truth. solvePnP on its corners in the rectified left image (no distortion
left there) gives its pose, and so how far away each corner really is. Over many board placements:

    true disparity = scale * measured disparity + p(u, v)      p: a cubic in the normalised pixel position

The fit is applied to every disparity map (perception/stereo_depth.py) when the robot's calib_dir has
depth_correction.npz. The file is ignored, with a note, if the stereo calibration or the depth net
(config depth.model/size) changed since the fit.

    robot_pick depth-calib-capture   live view on :8073; saves still board views. Arm at the view pose,
                                     board flat on the table, slid around the whole view, then a few
                                     tilted or raised (on a box)
    robot_pick depth-calib-solve     fit, print the error before/after (and on held-out views)
                                     -> <calib_dir>/depth_correction.npz
    robot_pick depth-check           the board's error with the correction (and without it)

Delete the file, or set config depth.correction: false, to go back to raw depth.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from robot_pick import calib_path

DEGREE = 3
MIN_VIEWS = 6
MIN_CORNERS = 12  # usable corners per saved view
RIDGE = 1.0  # px^2 per coefficient^2: keeps a direction the views do not pin down at "no correction"
GRID = (6, 4)  # coverage cells (columns x rows) reported by capture and solve


def correction_file() -> Path:  # the active robot's (config robots.<name>.calib_dir)
    return calib_path("depth_correction.npz")


def samples_dir() -> Path:
    return calib_path("depth_samples")


def stereo_fingerprint(path: Path) -> str:
    """Identifies a stereo calibration file: a correction fitted with another one does not apply."""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def model_id(depth_cfg: dict) -> str:
    """The depth net a correction was fitted with (config depth: model, size, variant)."""
    kind = depth_cfg.get("model", "crestereo")
    return f"{kind}:{depth_cfg.get('size', '240x320')}" + (f":{depth_cfg.get('variant', 'middlebury_d400')}"
                                                         if kind == "hitnet" else "")


def basis(u, v, size: tuple[int, int], degree: int = DEGREE) -> np.ndarray:
    """(..., T) monomials x^i y^j (i + j <= degree) of the pixel position normalised to [-1, 1]."""
    W, H = size
    x = (np.asarray(u, float) - W / 2) / (W / 2)
    y = (np.asarray(v, float) - H / 2) / (H / 2)
    return np.stack([x ** i * y ** (n - i) for n in range(degree + 1) for i in range(n, -1, -1)], -1)


@dataclass
class DepthCorrection:
    scale: float
    coeffs: np.ndarray  # of basis(), disparity px
    size: tuple[int, int]  # (W, H) of the rectified images it was fitted on
    degree: int
    p_range: tuple[float, float]  # p(u, v) seen at the fitted corners: the field is clipped to it
    stereo_id: str
    model: str
    meta: dict = field(default_factory=dict)
    _field: np.ndarray | None = field(default=None, repr=False)

    def offset(self, u, v) -> np.ndarray:
        return np.clip(basis(u, v, self.size, self.degree) @ self.coeffs, *self.p_range)

    def at(self, u, v, d) -> np.ndarray:
        """Corrected disparity of measured disparity d at pixels (u, v)."""
        return self.scale * np.asarray(d, float) + self.offset(u, v)

    def field(self) -> np.ndarray:
        if self._field is None:
            W, H = self.size
            v, u = np.mgrid[0:H, 0:W]
            self._field = self.offset(u, v).astype(np.float32)
        return self._field

    def apply(self, disp: np.ndarray, min_disp: float = 0.5) -> np.ndarray:
        """The corrected disparity map. Pixels with no usable disparity (< min_disp) stay unusable."""
        W, H = self.size
        if disp.shape != (H, W):
            raise ValueError(f"disparity {disp.shape[1]}x{disp.shape[0]}, correction fitted at {W}x{H}")
        return np.where(disp >= min_disp, self.scale * disp + self.field(), disp)

    def save(self, path: Path | None = None) -> Path:
        path = path or correction_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, scale=self.scale, coeffs=self.coeffs, size=np.array(self.size), degree=self.degree,
                 p_range=np.array(self.p_range), stereo_id=self.stereo_id, model=self.model,
                 meta=json.dumps(self.meta))
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> DepthCorrection | None:
        path = path or correction_file()
        if not path.is_file():
            return None
        z = np.load(path)
        return cls(float(z["scale"]), z["coeffs"], tuple(int(s) for s in z["size"]), int(z["degree"]),
                   tuple(float(p) for p in z["p_range"]), str(z["stereo_id"]), str(z["model"]),
                   json.loads(str(z["meta"])))


def load_for(depth_cfg: dict, stereo_id: str, size: tuple[int, int]) -> tuple[DepthCorrection | None, str | None]:
    """(the correction to apply or None, a note to print or None) for this depth net, stereo
    calibration and image size. config depth.correction: false switches it off."""
    if depth_cfg.get("correction", True) is False:
        return None, None
    c = DepthCorrection.load()
    if c is None:
        return None, None
    redo = "; redo depth-calib-capture and depth-calib-solve"
    if c.stereo_id != stereo_id:
        return None, f"depth correction ignored: fitted with another stereo calibration{redo}"
    if c.model != model_id(depth_cfg):
        return None, f"depth correction ignored: fitted with depth net {c.model}, config has {model_id(depth_cfg)}{redo}"
    if tuple(c.size) != tuple(size):
        return None, f"depth correction ignored: fitted at {c.size[0]}x{c.size[1]}, images are {size[0]}x{size[1]}{redo}"
    return c, None


# -- samples from the board --------------------------------------------------------------------------

def corner_samples(L_rect: np.ndarray, disp: np.ndarray, K: np.ndarray, baseline_m: float, spec,
                   square_mm: float | None = None, win: int = 3, min_disp: float = 0.5, edge_px: int = 8) -> dict | None:
    """Measured vs true disparity at every board corner in the rectified left image. disp: the RAW
    disparity map (no correction). The truth is the board's pose by solvePnP. None when too little of
    the board is seen, or too few corners have a disparity."""
    from robot_pick.perception.hand_eye import board_points, detect

    d = detect(L_rect, spec)
    if d is None:
        return None
    obj = board_points(d.squares, square_mm or spec.square_mm, d.ids, d.legacy, spec.dictionary)
    ok, rvec, tvec = cv2.solvePnP(obj, d.corners, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, d.corners, K, None, rvec, tvec)
    z_true = (obj @ cv2.Rodrigues(rvec)[0].T + tvec.reshape(1, 3))[:, 2]
    H, W = disp.shape
    meas = []
    for u, v in d.corners:
        u, v = int(round(u)), int(round(v))
        patch = disp[max(v - win, 0): v + win + 1, max(u - win, 0): u + win + 1]
        good = patch[patch >= min_disp]
        meas.append(float(np.median(good)) if good.size >= patch.size // 2 else np.nan)
    meas = np.array(meas)
    u, v = d.corners[:, 0], d.corners[:, 1]
    use = np.isfinite(meas) & (z_true > 0) & (u - meas >= edge_px)
    if use.sum() < MIN_CORNERS:
        return None
    fxb = K[0, 0] * baseline_m
    return {"u": u[use], "v": v[use], "d_meas": meas[use], "d_true": fxb / z_true[use], "z_true": z_true[use],
            "board_distance_m": float(z_true[use].mean()), "fx_baseline": fxb, "size": (W, H)}


def save_sample(s: dict, n: int, image: np.ndarray | None, meta: dict, folder: Path | None = None) -> Path:
    folder = folder or samples_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{n:02d}.npz"
    np.savez(path, u=s["u"], v=s["v"], d_meas=s["d_meas"], d_true=s["d_true"], z_true=s["z_true"],
             size=np.array(s["size"]), fx_baseline=s["fx_baseline"], meta=json.dumps(meta))
    if image is not None:
        cv2.imwrite(str(folder / f"{n:02d}_L.jpg"), image)
    return path


def load_samples(folder: Path | None = None) -> list[dict]:
    out = []
    for p in sorted((folder or samples_dir()).glob("*.npz")):
        z = np.load(p)
        out.append({"name": p.stem, "u": z["u"], "v": z["v"], "d_meas": z["d_meas"], "d_true": z["d_true"],
                    "z_true": z["z_true"], "size": tuple(int(s) for s in z["size"]),
                    "fx_baseline": float(z["fx_baseline"]), "meta": json.loads(str(z["meta"]))})
    return out


def coverage(samples: list[dict], size: tuple[int, int], grid: tuple[int, int] = GRID) -> np.ndarray:
    """(rows, cols) corner counts per image cell."""
    W, H = size
    cells = np.zeros(grid[::-1], int)
    for s in samples:
        c = np.clip((np.asarray(s["u"]) / W * grid[0]).astype(int), 0, grid[0] - 1)
        r = np.clip((np.asarray(s["v"]) / H * grid[1]).astype(int), 0, grid[1] - 1)
        np.add.at(cells, (r, c), 1)
    return cells


# -- fit -------------------------------------------------------------------------------------------

def _solve(dm, dt, B, w) -> np.ndarray:
    """Ridge least squares for [scale - 1 (per mean disparity), coeffs] on rows w; returns (scale, coeffs)."""
    m = float(np.mean(dm[w]))
    X = np.c_[dm[w] / m, B[w]]
    y = dt[w] - dm[w]
    A = X.T @ X + RIDGE * np.eye(X.shape[1])
    x = np.linalg.solve(A, X.T @ y)
    return np.r_[1.0 + x[0] / m, x[1:]]


def _fit_rows(dm, dt, B, iters: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(scale + coeffs, inlier rows): drops corners more than 3 robust sigmas off, then refits."""
    w = np.ones(len(dm), bool)
    for _ in range(iters):
        x = _solve(dm, dt, B, w)
        r = x[0] * dm + B @ x[1:] - dt
        sigma = 1.4826 * np.median(np.abs(r[w])) + 1e-9
        w_new = np.abs(r) <= max(3 * sigma, 0.25)
        if (w_new == w).all():
            break
        w = w_new
    return x, w


def _errors_mm(z_true, fxb, d) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (fxb / d - z_true) * 1000


def _stats(err: np.ndarray) -> dict:
    err = err[np.isfinite(err)]
    if not len(err):
        return {}
    return {"median_mm": round(float(np.median(err)), 2), "median_abs_mm": round(float(np.median(np.abs(err))), 2),
            "p90_abs_mm": round(float(np.percentile(np.abs(err), 90)), 2)}


def fit(samples: list[dict], stereo_id: str, model: str, degree: int = DEGREE) -> tuple[DepthCorrection, dict]:
    """The correction from saved board views, and a report: corner depth errors (mm) without and with
    it, on the views it was fitted on and on each view left out of the fit (the honest number)."""
    if len(samples) < MIN_VIEWS:
        raise ValueError(f"{len(samples)} board views: need at least {MIN_VIEWS} (run depth-calib-capture)")
    size = samples[0]["size"]
    if any(tuple(s["size"]) != tuple(size) for s in samples):
        raise ValueError("board views of different image sizes: run depth-calib-capture --fresh")
    cat = lambda k: np.concatenate([np.asarray(s[k], float) for s in samples])  # noqa: E731
    u, v, dm, dt, zt = cat("u"), cat("v"), cat("d_meas"), cat("d_true"), cat("z_true")
    fxb = np.concatenate([np.full(len(s["u"]), s["fx_baseline"]) for s in samples])
    view = np.concatenate([np.full(len(s["u"]), k) for k, s in enumerate(samples)])
    B = basis(u, v, size, degree)
    x, w = _fit_rows(dm, dt, B)
    p = B[w] @ x[1:]
    corr = DepthCorrection(float(x[0]), x[1:], tuple(size), degree, (float(p.min()), float(p.max())), stereo_id, model)
    held = np.full(len(dm), np.nan)
    for k in range(len(samples)):
        out = view == k
        xk, _ = _fit_rows(dm[~out], dt[~out], B[~out])
        held[out] = xk[0] * dm[out] + np.clip(B[out] @ xk[1:], *corr.p_range)
    cells = coverage(samples, size)
    report = {
        "views": len(samples), "corners": int(len(dm)), "outliers_dropped": int((~w).sum()),
        "board_distance_cm": [round(float(zt.min() * 100), 1), round(float(zt.max() * 100), 1)],
        "coverage": f"{int((cells > 0).sum())} of {cells.size} image cells have corners",
        "scale": round(corr.scale, 4), "offset_px": [round(v, 1) for v in corr.p_range],
        "without_correction": _stats(_errors_mm(zt, fxb, dm)),
        "with_correction": _stats(_errors_mm(zt, fxb, corr.at(u, v, dm))),
        "with_correction_held_out": _stats(_errors_mm(zt, fxb, held)),
    }
    corr.meta = {**report, "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"), "degree": degree}
    return corr, report


# -- capture ---------------------------------------------------------------------------------------

def capture(sd, cam, spec, meta: dict, port: int = 8073, target: int = 20, square_mm: float | None = None,
            still_px: float = 2.0, min_move: float = 0.06) -> int:
    """Live page; saves a board view when the board has been still for ~0.5 s and is somewhere new
    (as calib-capture decides). sd: a StereoDepth (its net and rectification; the correction is never
    applied here). The page tints the image cells that already have corners green."""
    from robot_pick.app.web import LatestImageServer
    from robot_pick.perception.hand_eye import detect

    folder = samples_dir()
    folder.mkdir(parents=True, exist_ok=True)
    have = load_samples(folder)
    n = len(have)
    poses: list[np.ndarray] = []
    server = LatestImageServer(port, title="depth correction (ChArUco)")
    print(f"live view: http://localhost:{port}   saving to {folder}   ({n} views already)  Ctrl+C stops\n"
          "  arm at the view pose; board flat on the table, slid around until every cell is green; then a few\n"
          "  views with the board tilted or raised on a box")
    prev, prev_ids, still_since = None, None, None
    try:
        while n < target:
            a, b, _ = cam.read()
            L, R = sd.rect.rectify(a, b)
            H, W = L.shape[:2]
            d = detect(cv2.resize(L, (W // 2, H // 2), interpolation=cv2.INTER_AREA), spec)
            msg, colour = "show the board (flat on the table first)", (0, 0, 255)
            corners = None
            if d is not None:
                corners = d.corners * 2
                same = prev is not None and prev_ids is not None and np.array_equal(prev_ids, d.ids)
                moved = float(np.abs(corners - prev).max()) if same else np.inf
                prev, prev_ids = corners, d.ids
                still_since = (still_since or time.time()) if moved < still_px * 2 else None
                (cx, cy), (bw, bh), ang = cv2.minAreaRect(corners.astype(np.float32))
                pose = np.array([cx / W, cy / W, np.sqrt(bw * bh) / W, np.radians(ang)])
                new = all(np.linalg.norm(pose[:3] - p[:3]) > min_move or abs(pose[3] - p[3]) > 0.25 for p in poses)
                if not new:
                    msg, colour = "move the board to a new spot (or tilt it)", (0, 165, 255)
                elif still_since is None or time.time() - still_since < 0.5:
                    msg, colour = f"hold still... ({len(d.ids)} corners)", (0, 255, 255)
                else:
                    disp = sd.model.disparity(L, R)  # raw: this is what the correction is fitted to
                    s = corner_samples(L, disp, sd.rect.K, sd.rect.baseline_m, spec, square_mm)
                    if s is None:
                        msg, colour = "too few corners with depth here: more of the board in view", (0, 165, 255)
                    else:
                        save_sample(s, n, L, meta, folder)
                        have.append(s)
                        poses.append(pose)
                        n += 1
                        err = np.median(_errors_mm(s["z_true"], s["fx_baseline"], s["d_meas"]))
                        print(f"saved view {n}/{target}: board at {s['board_distance_m'] * 100:.1f} cm, "
                              f"{len(s['u'])} corners, raw depth off by {err:+.1f} mm (median)")
                        msg, colour = f"saved {n}/{target}", (0, 255, 0)
                    still_since = None
            else:
                prev, prev_ids, still_since = None, None, None
            view = L.copy()
            cells = coverage(have, (W, H))
            gx, gy = GRID
            for r in range(gy):
                for c in range(gx):
                    x0, y0, x1, y1 = c * W // gx, r * H // gy, (c + 1) * W // gx, (r + 1) * H // gy
                    if cells[r, c]:
                        view[y0:y1, x0:x1] = (0.75 * view[y0:y1, x0:x1] + 0.25 * np.array([0, 255, 0])).astype(np.uint8)
                    cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0) if cells[r, c] else (0, 0, 255), 2)
            if corners is not None:
                for u, v in corners.astype(int):
                    cv2.circle(view, (int(u), int(v)), 6, (255, 0, 255), -1)
            view = cv2.resize(view, (1280, 1280 * H // W))
            cv2.putText(view, f"{msg}   [{n}/{target}]   cells with corners: {int((cells > 0).sum())}/{cells.size}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
            server.update(view)
    except KeyboardInterrupt:
        pass
    return n
