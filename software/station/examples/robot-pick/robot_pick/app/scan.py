"""Field scan: one smooth swipe of the base yaw (J1) at the look posture, stereo frames grabbed on the move.

  look (J1 0) -> J1 -sweep -> one continuous move to J1 +sweep (frames captured) -> back to J1 0

The arm does not stop for pictures. While the sweep runs, two background threads work:
  StatePoller   reads the arm's joints as fast as the API answers (stamped mid-request, the API gives
                no sensor time), so every frame can be paired with the joints *at its exposure*;
  SweepCapture  reads the cameras flat out (no HTTP, no sleeps: a stale buffer would lie about time),
                scores each frame's sharpness and keeps only the sharpest frame per J1 bin
                (bins every `scan.every_deg` across the sweep; a 1080p pair is ~12 MB).
After the sweep each kept frame gets its pose by interpolating the joint samples at
(grab time - camera latency), and frames are dropped when J1 turned too fast or the image is much
blurrier than a still frame of the same sweep. Then depth + detection on each kept frame (the scene's
detector: config detect.backend or --backend), objects located in BASE, merged across frames
(within `scan.merge_radius_m`, ~2 cm) and recorded in the object DB as one observation round.

Every move goes through SafeArm (move_to_joints: planned, checked, confirmed with --real). The sweep
runs at <= `scan.speed_fraction` of the API's max speed; a failed leg stops the scan (no more moves).
Camera poses come from the scene's read-only arm (the real one), not the SafeArm's: without --real
that one is the twin, which jumps instantly and is not where the cameras are.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field, replace

import numpy as np

DEFAULTS = {
    "sweep_deg": 35.0,          # J1 from -this to +this about the look pose's J1
    "every_deg": 14.0,          # one frame per this much J1 (bins across the sweep)
    "max_frames": 6,            # cap: detection cost is frames x (depth + detect)
    "speed_fraction": 0.15,     # sweep speed, of the API's max (0.15 -> 225 steps/s ~ 20 deg/s of J1)
    "camera_latency_s": 0.06,   # exposure happened this long before the grab call (UVC webcams; not calibrated)
    "state_latency_s": 0.02,    # joints read this long before the API answered (station frame age)
    "state_period_s": 0.02,     # pause between joint reads
    "drain_frames": 4,          # camera frames thrown away at the start (buffered while moving to the start)
    "tail_s": 0.3,              # keep capturing this long after the sweep ends (a still frame at the end)
    "max_speed_deg_s": 30.0,    # drop frames grabbed while J1 turned faster than this
    "min_sharpness_ratio": 0.5,  # drop frames less sharp than this x a still frame's (interpolated along J1)
    "max_pose_gap_s": 0.25,     # drop frames with no joint reading this close in time
    "merge_radius_m": 0.02,     # the same object seen in several frames: merged within this (xy)
    "cameras": ["left"],        # detect in these rectified images per frame (frames overlap: left is enough)
}


def scan_cfg(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("scan") or {})}


# -- data ------------------------------------------------------------------------------------------

@dataclass
class StateSample:
    t: float  # when the joints were read (s, time.time() clock)
    q: np.ndarray  # (8,) rad
    tcp: np.ndarray  # 4x4 tool pose in BASE


@dataclass
class Frame:
    a: np.ndarray  # raw frames, config order (the rectifier knows if they are swapped)
    b: np.ndarray
    t_grab: float  # time.time() just before the grab
    sharpness: float
    j1_est_deg: float  # J1 from the latest joint reading at grab time (for binning only)
    bin: int
    # filled by pair_frames:
    t: float = math.nan  # estimated exposure time
    q: np.ndarray | None = None
    tcp: np.ndarray | None = None
    speed_deg_s: float = math.nan  # J1 speed at that time
    gap_s: float = math.nan  # time to the nearest joint reading
    keep: bool = True
    why: str = ""


@dataclass
class ScanObject:
    obs: object  # merged ObjectObs (BASE)
    frames: list[int] = field(default_factory=list)  # indices (into the kept frames) that saw it
    members: list = field(default_factory=list)  # the per-frame ObjectObs merged into it
    in_view: int = 0  # kept frames it was in view of (filled by scan_field)
    db_id: int | None = None


# -- pure helpers (tested offline) -----------------------------------------------------------------

def sharpness(img: np.ndarray, rows: tuple[float, float] = (0.0, 0.6), width: int = 480) -> float:
    """Blur metric: variance of the Laplacian of the grey image, downscaled to `width` px, over a band of
    rows (default the top 60 %: the jaws hang into the bottom of both cameras' views and move with them,
    so they look sharp whatever the arm does). Higher = sharper; motion blur lowers it."""
    import cv2

    H = img.shape[0]
    g = img[int(rows[0] * H): max(int(rows[0] * H) + 2, int(rows[1] * H))]  # crop first: cheap in the capture loop
    if g.shape[1] > width:
        g = cv2.resize(g, (width, max(2, round(g.shape[0] * width / g.shape[1]))), interpolation=cv2.INTER_AREA)
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def interp_pose(samples: list[StateSample], t: float, fk=None) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Joints and tool pose at time t, linearly interpolated between the joint readings around it (clamped
    at the ends). Returns (q, tcp, J1 speed deg/s, time to the nearest reading s). fk(q8) -> 4x4: the
    tool pose of interpolated joints (corrected by the reading's own pose, so it agrees with the API);
    without fk, the nearest reading's pose turned about the base axis by the J1 difference."""
    if not samples:
        raise ValueError("no joint readings")
    ts = np.array([s.t for s in samples])
    i = int(np.searchsorted(ts, t))
    if i <= 0:
        a = b = samples[0]
    elif i >= len(samples):
        a = b = samples[-1]
    else:
        a, b = samples[i - 1], samples[i]
    gap = float(min(abs(t - a.t), abs(t - b.t)))
    w = float(np.clip((t - a.t) / (b.t - a.t), 0.0, 1.0)) if b.t > a.t else 0.0
    speed = j1_speed(samples, t)
    q = a.q + w * (b.q - a.q)
    near = a if w <= 0.5 else b
    if fk is not None:
        # the correction is ~identity when fk is the API's own model: the API's pose exactly at the
        # readings, the model's J1 axis between them
        tcp = _left_correct(near.tcp, fk(near.q)) @ fk(q) if near.tcp is not None else fk(q)
    else:
        tcp = _rot_z(float(q[0] - near.q[0])) @ near.tcp
    return q, tcp, speed, gap


def _left_correct(T_api: np.ndarray, T_model: np.ndarray) -> np.ndarray:
    """The BASE-frame correction C with C @ T_model = T_api."""
    return T_api @ np.linalg.inv(T_model)


def j1_speed(samples: list[StateSample], t: float, half_window_s: float = 0.1) -> float:
    """J1 speed (deg/s) at time t: least-squares slope of the readings within +-half_window_s (at least the
    two on each side). Not from two adjacent readings: /arms returns the latest station frame, so polls
    repeat a value and then jump (adjacent pairs read 0, then twice the true speed)."""
    if len(samples) < 2:
        return 0.0
    ts = np.array([s.t for s in samples])
    sel = np.flatnonzero(np.abs(ts - t) <= half_window_s)
    i = int(np.searchsorted(ts, t))
    sel = np.union1d(sel, np.arange(max(0, i - 2), min(len(samples), i + 2)))
    tt = ts[sel]
    if np.ptp(tt) <= 0:
        return 0.0
    j1 = np.array([samples[k].q[0] for k in sel])
    return math.degrees(float(np.polyfit(tt - tt.mean(), j1, 1)[0]))


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def pair_frames(frames: list[Frame], samples: list[StateSample], camera_latency_s: float, fk=None) -> None:
    """Give every frame the joints and tool pose at its exposure (grab time - camera latency)."""
    for f in frames:
        f.t = f.t_grab - camera_latency_s
        f.q, f.tcp, f.speed_deg_s, f.gap_s = interp_pose(samples, f.t, fk)


def sweep_bins(start_deg: float, end_deg: float, every_deg: float, max_frames: int) -> np.ndarray:
    """J1 angles (deg) to take one frame each at, evenly across the sweep, ends included."""
    n = int(np.clip(round(abs(end_deg - start_deg) / max(every_deg, 1e-6)) + 1, 1, max(1, max_frames)))
    return np.linspace(start_deg, end_deg, n) if n > 1 else np.array([(start_deg + end_deg) / 2])


def bin_of(j1_deg: float, centres: np.ndarray) -> int:
    return int(np.argmin(np.abs(centres - j1_deg)))


class BinKeeper:
    """The sharpest frame per J1 bin (thread-safe offer/take)."""

    def __init__(self, centres: np.ndarray):
        self.centres = np.asarray(centres, float)
        self.best: dict[int, Frame] = {}
        self.seen = 0
        self.lock = threading.Lock()

    def offer(self, f: Frame) -> bool:
        with self.lock:
            self.seen += 1
            cur = self.best.get(f.bin)
            if cur is None or f.sharpness > cur.sharpness:
                self.best[f.bin] = f
                return True
            return False

    def frames(self) -> list[Frame]:
        with self.lock:
            return [self.best[k] for k in sorted(self.best)]


def select_frames(frames: list[Frame], *, max_speed_deg_s: float, min_sharpness_ratio: float,
                  max_gap_s: float = 0.25, still_deg_s: float = 2.0) -> list[Frame]:
    """Mark (f.keep, f.why) and return the frames to use. Dropped: no joint reading near its time; J1
    turning faster than max_speed_deg_s; sharpness below min_sharpness_ratio x the still frames' (J1 speed
    < still_deg_s: the sweep's ends), interpolated along J1 because the view's content changes with it.
    Without a still frame the sharpest frame is the reference."""
    still = sorted((f for f in frames if abs(f.speed_deg_s) < still_deg_s and f.q is not None),
                   key=lambda f: f.q[0])
    if still:
        xs = np.array([f.q[0] for f in still])
        ys = np.array([f.sharpness for f in still])
        ref = lambda f: float(np.interp(f.q[0], xs, ys))  # noqa: E731 (np.interp clamps outside)
    else:
        top = max((f.sharpness for f in frames), default=0.0)
        ref = lambda f: top  # noqa: E731
    out = []
    for f in frames:
        f.keep, f.why = True, ""
        if f.q is None or not (f.gap_s <= max_gap_s):
            f.keep, f.why = False, f"no joint reading within {max_gap_s * 1000:.0f} ms"
        elif abs(f.speed_deg_s) > max_speed_deg_s:
            f.keep, f.why = False, f"J1 turning {abs(f.speed_deg_s):.0f} deg/s (> {max_speed_deg_s:.0f})"
        elif f.sharpness < min_sharpness_ratio * ref(f):
            f.keep, f.why = False, f"blurred: sharpness {f.sharpness:.0f} < {min_sharpness_ratio:.2f} x {ref(f):.0f} (still)"
        if f.keep:
            out.append(f)
    return out


def merge_frames(per_frame: list[list], radius: float = 0.02) -> list[ScanObject]:
    """One object per physical thing over all frames. An observation joins the nearest object (xy within
    `radius` of its running centre) of the same kind (labels agree like 'ball'/'red ball', colours, where
    measured, agree) that no other observation of the same frame has joined; otherwise it starts a new one.
    The merged object: centre and top = median of its sightings (latency errors of moving frames average
    out), footprint and colour of the sighting with the most 3D points, the best score, the name seen most
    (ties: higher score)."""
    from robot_pick.perception.objects import _same_kind

    order = sorted(((k, o) for k, objs in enumerate(per_frame) for o in objs if o is not None),
                   key=lambda ko: -ko[1].score)
    groups: list[ScanObject] = []
    for k, o in order:
        best, best_d = None, radius
        for g in groups:
            if k in g.frames or not any(_same_kind(m, o) for m in g.members):
                continue
            c = np.mean([m.centroid[:2] for m in g.members], axis=0)
            d = float(np.hypot(*(c - o.centroid[:2])))
            if d < best_d:
                best, best_d = g, d
        if best is None:
            groups.append(ScanObject(o, [k], [o]))
        else:
            best.frames.append(k)
            best.members.append(o)
    for g in groups:
        ms = g.members
        base = max(ms, key=lambda m: (m.n_points, m.score))
        names: dict[str, tuple[int, float]] = {}
        for m in ms:
            n, s = names.get(m.label, (0, 0.0))
            names[m.label] = (n + 1, max(s, m.score))
        label = max(names, key=lambda lb: names[lb])
        cxy = np.median([m.centroid[:2] for m in ms], axis=0)
        cz = float(np.median([m.centroid[2] for m in ms]))
        top = float(np.median([m.top_z for m in ms]))
        cams = "".join(c for c in "LR" if any(c in m.cameras for m in ms))
        g.obs = replace(base, label=label, score=max(m.score for m in ms), centroid=np.array([cxy[0], cxy[1], cz]),
                        top_z=top, cameras=cams)
        g.frames = sorted(set(g.frames))
    return groups


def drop_jaws(objs: list, tcp: np.ndarray, r: float, min_top: float = 0.04) -> list:
    """Drop tall 'objects' within r (xy) of the tool point: the jaws seen by their own cameras (config
    detect.ignore_tall_near_xy_r; here relative to where the tool is in this frame, since it swings)."""
    x, y = tcp[0, 3], tcp[1, 3]
    return [o for o in objs if not (o.top_z > min_top and math.hypot(o.centroid[0] - x, o.centroid[1] - y) < r)]


# -- background threads ----------------------------------------------------------------------------

class StatePoller(threading.Thread):
    """Reads the arm's joints in a loop; each reading stamped at the middle of its request, minus the
    station's own latency (the API's /arms has no sensor timestamp)."""

    def __init__(self, reader, period_s: float = 0.02, latency_s: float = 0.0):
        super().__init__(daemon=True, name="scan-state")
        self.reader, self.period, self.latency = reader, period_s, latency_s
        self.samples: list[StateSample] = []
        self.errors = 0
        self._halt = threading.Event()
        self.lock = threading.Lock()

    def read_once(self) -> StateSample | None:
        t0 = time.time()
        try:
            s = self.reader.state()
        except Exception:
            self.errors += 1
            return None
        t1 = time.time()
        sample = StateSample((t0 + t1) / 2 - self.latency, np.asarray(s.q, float).copy(), np.asarray(s.tcp, float).copy())
        with self.lock:
            self.samples.append(sample)
        return sample

    def latest(self) -> StateSample | None:
        with self.lock:
            return self.samples[-1] if self.samples else None

    def run(self) -> None:
        while not self._halt.is_set():
            self.read_once()
            self._halt.wait(self.period)

    def stop(self) -> list[StateSample]:
        self._halt.set()
        self.join(2.0)
        self.read_once()  # one more after the motion: the end is bracketed
        with self.lock:
            return list(self.samples)


class SweepCapture(threading.Thread):
    """Reads the stereo camera flat out; keeps the sharpest pair per J1 bin (J1 from the poller's latest
    reading: good enough to bin; the exact pose comes later from pair_frames)."""

    def __init__(self, cam, poller: StatePoller, keeper: BinKeeper, drain: int = 4):
        super().__init__(daemon=True, name="scan-capture")
        self.cam, self.poller, self.keeper, self.drain = cam, poller, keeper, drain
        self._halt = threading.Event()
        self.ready = threading.Event()  # set once drained and the first (still) frame is kept: start the sweep
        self.error: Exception | None = None
        self.n = 0

    def run(self) -> None:
        try:
            for _ in range(self.drain):  # frames buffered while the arm moved to the start
                self.cam.read()
            while not self._halt.is_set():
                a, b, t = self.cam.read()
                self.n += 1
                s = self.poller.latest()
                if s is None:
                    continue
                j1 = math.degrees(float(s.q[0]))
                sh = min(sharpness(a), sharpness(b))
                self.keeper.offer(Frame(a, b, t, sh, j1, bin_of(j1, self.keeper.centres)))
                self.ready.set()
        except Exception as e:  # report after the sweep; never kill the motion
            self.error = e
        finally:
            self.ready.set()  # never leave the sweep waiting

    def stop(self) -> None:
        self._halt.set()
        self.join(3.0)


# -- per-frame perception --------------------------------------------------------------------------

def locate_frame(scene, f: Frame, prompts: list[str], cameras: list[str]) -> dict:
    """Depth + detection + 3D location for one kept frame (the same steps as Scene.observe, on a frame
    grabbed earlier at a known pose). Returns the view: located objects, detections, images, timings."""
    from robot_pick.app.scene import _small_on_table
    from robot_pick.perception.detect import canonical_label, nms
    from robot_pick.perception.objects import localize, merge_views

    cfg = scene.cfg
    T_bc = f.tcp @ scene.T_tool_cam
    t0 = time.perf_counter()
    L, depth, K = scene.depth.compute(f.a, f.b)
    R = scene.depth.last_right
    t1 = time.perf_counter()
    images = {"L": L, "R": R}
    cams = [c[0].upper() for c in cameras]
    min_score = cfg["detect"].get("min_score", 0.1)
    max_frac = cfg["detect"].get("max_box_frac", 0.4)
    area = L.shape[0] * L.shape[1]
    dets = []
    for cam in cams:
        for d in nms([replace(d, label=canonical_label(d.label), phrase=d.phrase or d.label)
                      for d in scene.detector.detect(images[cam], prompts)]):
            if (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) <= max_frac * area and d.score >= min_score:
                dets.append((cam, d))
    t2 = time.perf_counter()
    baseline = scene.depth.rect.baseline_m
    max_z = f.tcp[2, 3] - 0.01  # below the jaw tips
    located = [localize(d, L, depth, K, T_bc, max_z=max_z, ignore=scene.self_mask, camera=cam, baseline_m=baseline)
               for cam, d in dets]
    for i, ((cam, d), o) in enumerate(zip(dets, located)):
        if o is None:
            located[i] = _small_on_table(cfg, d, L, depth, K, T_bc, cam, baseline)
    prefer = list(dict.fromkeys(canonical_label(p) for p in prompts))
    objs, _ = merge_views([o for o in located if o is not None], prefer=prefer)
    ig = cfg["detect"].get("ignore_tall_near_xy_r")
    if ig:
        objs = drop_jaws(objs, f.tcp, float(ig[2]))
    return {"objects": objs, "dets": dets, "located": located, "L": L, "depth": depth, "K": K, "T_bc": T_bc,
            "ms": {"depth": (t1 - t0) * 1000, "detect": (t2 - t1) * 1000}}


# -- the scan --------------------------------------------------------------------------------------

def _slow(safe, fn, fraction: float):
    """One move at <= `fraction` of the API's max speed (only ever lowers it)."""
    from robot_pick.arm.safety import SPEED_MAX

    old = safe.speed
    safe.speed = min(old, int(round(fraction * SPEED_MAX)))
    try:
        return fn()
    finally:
        safe.speed = old


def scan_field(cfg: dict, safe, scene, prompts: list[str], *, sweep_deg: float | None = None, out=print,
               out_dir=None, record: bool = True) -> dict:
    """The swipe: look -> J1 -sweep -> (frames on the move) J1 +sweep -> back to the look pose's J1; then
    depth + detection on the kept frames, objects merged across frames into the object DB.
    Returns {"ok", "moves", "frames", "dropped", "objects": [ScanObject], "ids", "timing", ...}."""
    from robot_pick.app.scene import go_view

    sc = scan_cfg(cfg)
    half = float(sweep_deg if sweep_deg is not None else sc["sweep_deg"])
    look = np.radians(cfg["poses"]["look"]["joints_deg"]).astype(float)
    if 2 * half > safe.max_delta_deg:
        return {**_result(False, [], [], [], [], [], {}, "blocked"), "problems": [
            f"a {2 * half:.0f} deg sweep exceeds the {safe.max_delta_deg} deg single-move limit"]}
    start, end = look.copy(), look.copy()
    start[0] -= math.radians(half)
    end[0] += math.radians(half)
    reader = getattr(scene, "arm", None) or safe.arm  # the REAL arm's joints: where the cameras are
    timing: dict[str, float] = {}
    moves: list[tuple[str, str]] = []
    T0 = time.perf_counter()

    def leg(name: str, fn) -> bool:
        r = fn()
        moves.append((name, str(r.get("status"))))
        if not r.get("ok"):
            out(f"scan: '{name}' did not complete ({r.get('status')}): {r.get('problems', '')}. No further moves.")
        return bool(r.get("ok"))

    q_now = np.asarray(safe.arm.state().q[:7], float)
    if np.degrees(np.abs(q_now - start[:7])).max() > 2.0:  # not already at the sweep's start
        if np.degrees(np.abs(q_now - look[:7])).max() > 2.0 and not leg("look", lambda: go_view(cfg, safe)):
            return _result(False, moves, [], [], [], [], timing, "stopped before the sweep")
        if not leg("sweep start", lambda: safe.move_to_joints(start, label=f"scan: J1 {-half:+.0f} deg (sweep start)")):
            return _result(False, moves, [], [], [], [], timing, "stopped before the sweep")
    timing["to_start_s"] = time.perf_counter() - T0

    centres = sweep_bins(math.degrees(start[0]), math.degrees(end[0]), sc["every_deg"], sc["max_frames"])
    keeper = BinKeeper(centres)
    poller = StatePoller(reader, sc["state_period_s"], sc["state_latency_s"])
    poller.read_once()
    cap = SweepCapture(scene.cam, poller, keeper, drain=int(sc["drain_frames"]))
    poller.start()
    cap.start()
    cap.ready.wait(1.5)  # drained, and a still frame at the start kept, before the arm turns
    t_sweep = time.perf_counter()
    try:
        swept = leg("sweep", lambda: _slow(safe, lambda: safe.move_to_joints(
            end, label=f"scan: sweep J1 {-half:+.0f} -> {half:+.0f} deg"), sc["speed_fraction"]))
        time.sleep(sc["tail_s"])  # a still frame at the end
    finally:
        cap.stop()
        samples = poller.stop()
    timing["sweep_s"] = time.perf_counter() - t_sweep
    if cap.error is not None:
        out(f"scan: camera thread failed: {cap.error!r}")
    if swept:
        t_back = time.perf_counter()
        leg("back to centre", lambda: safe.move_to_joints(look, label="scan: back to the centre (look)"))
        timing["back_s"] = time.perf_counter() - t_back

    frames = keeper.frames()
    fk = getattr(getattr(safe, "model", None), "tcp", None)
    if samples:
        pair_frames(frames, samples, sc["camera_latency_s"], fk)
    kept = select_frames(frames, max_speed_deg_s=sc["max_speed_deg_s"], min_sharpness_ratio=sc["min_sharpness_ratio"],
                         max_gap_s=sc["max_pose_gap_s"]) if samples else []
    dropped = [f for f in frames if not f.keep or not samples]
    j1s = [math.degrees(s.q[0]) for s in samples]
    if samples and max(j1s) - min(j1s) < 1.0:
        out("scan: the cameras did not turn (simulated motion, or the arm held): every frame is the same view")
        kept = kept[:1]
    out(f"scan: {cap.n} camera frames during the sweep, {len(samples)} joint readings, "
        f"{len(frames)} bins filled, {len(kept)} sharp frames kept")
    for f in dropped:
        out(f"  dropped frame at J1 {f.j1_est_deg:+.1f} deg: {f.why or 'no joint readings'}")

    t_proc = time.perf_counter()
    views = []
    for f in kept:
        v = locate_frame(scene, f, prompts, sc["cameras"])
        v["frame"] = f
        views.append(v)
        out(f"  frame J1 {math.degrees(f.q[0]):+6.1f} deg  {f.speed_deg_s:+5.1f} deg/s  sharp {f.sharpness:5.0f}  "
            f"depth {v['ms']['depth']:.0f} ms  detect {v['ms']['detect']:.0f} ms  -> {len(v['objects'])} objects")
    timing["process_s"] = time.perf_counter() - t_proc
    merged = merge_frames([v["objects"] for v in views], radius=sc["merge_radius_m"])
    from robot_pick.perception.objects import should_be_visible

    for m in merged:
        m.in_view = sum(should_be_visible(m.obs.centroid, v["T_bc"], v["K"], v["depth"]) or k in m.frames
                        for k, v in enumerate(views))
    ids = []
    if record and views:
        mid = views[len(views) // 2]["T_bc"]
        ids = scene.db.record([m.obs for m in merged], camera=mid, should_see=lambda p: any(
            should_be_visible(p, v["T_bc"], v["K"], v["depth"]) for v in views))
        for m, i in zip(merged, ids):
            m.db_id = i
    timing["total_s"] = time.perf_counter() - T0
    res = _result(bool(views) and all(s == "reached" for _, s in moves), moves, frames, dropped, views, merged, timing,
                  "ok" if views else "no usable frames")
    res["ids"] = ids
    res["sheet"] = _contact_sheet(views, merged, out_dir) if views else None
    if res["sheet"] is not None and getattr(scene, "server", None):
        try:
            import cv2

            scene.server.update(cv2.imread(str(res["sheet"])))
        except Exception:
            pass
    if getattr(scene, "rerun", False) and views:
        log_rerun(views, merged, samples, out=out)
    return res


def _result(ok, moves, frames, dropped, views, merged, timing, status) -> dict:
    return {"ok": ok, "status": status, "moves": moves, "frames": frames, "dropped": dropped, "views": views,
            "objects": merged, "timing": timing, "ids": [], "sheet": None}


def print_scan(r: dict, out=print) -> None:
    t = r["timing"]
    for p in r.get("problems", []):
        out(f"  BLOCKED: {p}")
    out(f"scan {r['status']}: moves {', '.join(f'{n} {s}' for n, s in r['moves']) or 'none'}")
    out("  time: " + ", ".join(f"{k[:-2]} {v:.1f} s" for k, v in t.items()))
    objs = sorted(r["objects"], key=lambda m: (-len(m.frames), -m.obs.score))
    out(f"  {len(objs)} objects from {len(r['views'])} frames (merged within ~2 cm):")
    for m in objs:
        o = m.obs
        c, (l, w, h) = o.centroid * 100, (v * 100 for v in o.size)
        out(f"  #{m.db_id if m.db_id is not None else '-':<3} {o.label:16s} {o.score:4.2f}  at ({c[0]:5.1f}, {c[1]:5.1f}) cm  "
            f"top {o.top_z * 100:4.1f} cm  size {l:.1f} x {w:.1f} x {h:.1f} cm  colour {o.colour or '-':6s} "
            f"seen in {len(m.frames)}/{max(m.in_view, len(m.frames))} frames")
    if r.get("sheet"):
        out(f"  frames: {r['sheet']}")


def _contact_sheet(views: list[dict], merged: list[ScanObject], out_dir=None):
    """The kept frames side by side (left images, detections drawn, J1 on each): data/observations/scan_*.jpg."""
    import cv2

    from robot_pick import ROOT

    tiles = []
    for k, v in enumerate(views):
        img = v["L"].copy()
        f = v["frame"]
        for (cam, d), o in zip(v["dets"], v["located"]):
            if cam != "L":
                continue
            x0, y0, x1, y1 = (int(c) for c in d.box)
            col = (0, 200, 0) if o is not None else (0, 0, 220)
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 5)
            cv2.putText(img, f"{d.label} {d.score:.2f}", (x0, max(50, y0 - 15)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, col, 4)
        n = sum(k in m.frames for m in merged)
        cv2.putText(img, f"J1 {math.degrees(f.q[0]):+.0f} deg  {abs(f.speed_deg_s):.0f} deg/s  {n} objects",
                    (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 6)
        tiles.append(cv2.resize(img, (640, round(640 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA))
    cols = min(3, len(tiles))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    d = ROOT / "data" / "observations" if out_dir is None else out_dir
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"scan_{time.strftime('%Y%m%d-%H%M%S')}.jpg"
    cv2.imwrite(str(path), sheet)
    return path


def log_rerun(views: list[dict], merged: list[ScanObject], samples: list[StateSample], out=print) -> None:
    """The scan in Rerun (BASE frame): every kept frame's camera and image, the merged cloud, the camera
    path over the sweep, and the merged objects with how many frames saw each."""
    try:
        import cv2
        import rerun as rr

        from robot_pick.perception.cloud import depth_to_points, transform, voxel_downsample

        P, C = [], []
        for k, v in enumerate(views):
            T, K, L = v["T_bc"], v["K"], v["L"]
            rgb = cv2.cvtColor(L, cv2.COLOR_BGR2RGB)
            pts, cols = depth_to_points(v["depth"], K, rgb, stride=6, z_max=0.5)
            P.append(transform(pts, T))
            C.append(cols)
            s = 0.25
            Ks = K.copy()
            Ks[:2] *= s
            small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            rr.log(f"world/scan/cam{k}", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
            rr.log(f"world/scan/cam{k}/image", rr.Pinhole(image_from_camera=Ks, resolution=[small.shape[1], small.shape[0]],
                                                          image_plane_distance=0.05))
            rr.log(f"world/scan/cam{k}/image", rr.Image(small))
        if P:
            pts, cols = voxel_downsample(np.vstack(P), np.vstack(C), 0.004)
            rr.log("world/scan/cloud", rr.Points3D(pts, colors=cols, radii=0.0015))
        if samples:
            rr.log("world/scan/tool_path", rr.LineStrips3D([[s.tcp[:3, 3] for s in samples]], colors=[255, 160, 0]))
        if merged:
            o = [m.obs for m in merged]
            rr.log("world/scan/objects", rr.Boxes3D(
                centers=[[x.centroid[0], x.centroid[1], x.top_z / 2] for x in o],
                half_sizes=[[x.size[0] / 2, x.size[1] / 2, max(x.size[2], 0.002) / 2] for x in o],
                rotation_axis_angles=[rr.RotationAxisAngle(axis=[0, 0, 1], radians=x.yaw) for x in o],
                labels=[f"#{m.db_id} {m.obs.label} x{len(m.frames)}" for m in merged]))
        else:
            rr.log("world/scan/objects", rr.Clear(recursive=False))
        from robot_pick.app import viz_demo

        viz_demo.scan_views(views, merged)  # the best frame into the camera/depth panels, boxes coloured by fruit
    except Exception as e:  # the viewer must never break the scan
        out(f"scan: Rerun logging failed: {e!r}")


# -- command ---------------------------------------------------------------------------------------

def cmd_scan(cfg: dict, args) -> int:
    import subprocess
    import sys

    from robot_pick.app.scene import Scene, _prompts, _safe

    safe = _safe(cfg, args.real)
    scene = Scene(cfg, backend=args.backend, rerun=args.rerun, live=True)
    try:
        if not args.real:
            print("SIMULATED scan: the twin sweeps, the cameras stay where the real arm is (one view)")
        g = safe.arm.state().gripper
        if scene.self_mask is not None and abs(g - scene.mask_gripper) > 0.05:
            print(f"  note: jaws at {g:.2f}, the self mask was made at {scene.mask_gripper:.2f}: "
                  f"the jaws may be seen as an object (arm-gripper {scene.mask_gripper:.2f} --real fixes it)")
        r = scan_field(cfg, safe, scene, _prompts(cfg, args.prompt), sweep_deg=args.sweep)
        print_scan(r)
        if r.get("sheet") and not args.no_open and sys.platform == "darwin":
            subprocess.run(["open", str(r["sheet"])], check=False)
        return 0 if r["ok"] else 1
    finally:
        scene.close()


def add_commands(sub) -> None:
    s = sub.add_parser("scan", help="quick field scan: one smooth J1 swipe at the look pose, frames on the move, "
                       "objects merged into the DB. Simulated unless --real")
    s.add_argument("--prompt", action="append", help="extra text prompt (repeatable); config detect.prompts always")
    s.add_argument("--backend", choices=["yolo_world", "grounding_dino", "colour"],
                   help="override detect.backend (yolo_world: ~0.3 s per frame instead of ~3.5 s)")
    s.add_argument("--sweep", type=float, default=None, help="J1 half-range in deg (default config scan.sweep_deg, 35)")
    s.add_argument("--real", action="store_true", help="move the REAL arm (each move asks for 'go')")
    s.add_argument("--rerun", action="store_true", help="log frames, cloud and merged objects to Rerun")
    s.add_argument("--no-open", action="store_true", help="do not open the frames sheet")


COMMANDS = {"scan": cmd_scan}
