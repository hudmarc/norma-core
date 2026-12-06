"""The robot as a small set of tools. One implementation, three ways in:

  Python      RobotTools(cfg).call("find_objects", {"query": "red ball"})
  HTTP API    robot-pick serve      POST /tools/<name> with a JSON body (app/api.py)
  Claude      robot-pick agent      a tool-use loop that calls these (agent/agent.py)

Rules (PLAN.md section 3):
- No tool takes coordinates. Callers choose object ids and plan ids; all geometry is computed here.
- Motion goes through SafeArm. Real motion needs real=True, and every move still asks for 'go' on the
  terminal that runs the tools (no --auto until P5 passes).

Tool results are small JSON-able dicts. Positions are given in cm, and in words ("position_hint"), for
people and for the agent. No tool takes a position back.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import numpy as np

STATUSES = ("present", "remembered", "gone")


def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


TOOL_SPECS: list[dict] = [
    {
        "name": "describe_scene",
        "description": "Short summary of the objects the robot remembers (from its object memory; does not look "
                       "again). Use it to answer what is on the table.",
        "input_schema": _schema({}, []),
    },
    {
        "name": "find_objects",
        "description": "Search the object memory for things matching a description, e.g. 'red ball' or 'cube'; "
                       "an empty query lists everything. Returns up to 5 objects, best first, each with id, label, "
                       "measured colour, status (present = seen in the latest look; remembered = not seen lately, "
                       "maybe hidden or out of view; gone = looked where it was and it was not there), age_s since it "
                       "was last seen, confidence, and a position hint in words.",
        "input_schema": _schema({"query": {"type": "string", "description": "what to look for; '' for all"}},
                                ["query"]),
    },
    {
        "name": "refresh_view",
        "description": "Look at the table again: move the arm to its viewing pose (real arm: the operator confirms "
                       "the move) and run detection with both cameras, updating the object memory. Optional extra "
                       "words to look for, e.g. ['red ball']: detection always looks for its standard list too. "
                       "Returns what was seen, what is new, and what was expected but missing.",
        "input_schema": _schema({"look_for": {"type": "array", "items": {"type": "string"},
                                              "description": "extra object descriptions to detect; [] for none"}},
                                ["look_for"]),
    },
    {
        "name": "look",
        "description": "Look with both cameras from wherever the arm is now: the arm does not move. Always gives the "
                       "pictures, the depth map and the detections; object positions (and the object memory) are "
                       "updated only when the arm's pose and the camera-on-gripper calibration are available. "
                       "Optional extra words to look for, e.g. ['red ball'].",
        "input_schema": _schema({"look_for": {"type": "array", "items": {"type": "string"},
                                              "description": "extra object descriptions to detect; [] for none"}},
                                ["look_for"]),
    },
    {
        "name": "plan_grasp",
        "description": "Plan a top-down grasp of one object from memory by its id. No motion. Returns a plan_id, "
                       "whether it is feasible and why not, the jaw opening and the object's width across the jaws.",
        "input_schema": _schema({"object_id": {"type": "integer"}}, ["object_id"]),
    },
    {
        "name": "execute",
        "description": "Carry out a grasp plan: move above the object, look again from close up, grasp it across "
                       "its narrow side, lift, and check that the jaws hold something. The real arm asks the operator "
                       "to confirm each move. Returns picked true/false and the reason.",
        "input_schema": _schema({"plan_id": {"type": "string"}}, ["plan_id"]),
    },
    {
        "name": "put_down",
        "description": "Put the object currently held back down where it was picked up, open the jaws and lift.",
        "input_schema": _schema({}, []),
    },
]
TOOL_SPECS += [
    {
        "name": "scan_workspace",
        "description": "Search the whole work area: move the arm through several viewpoints around its base (real "
                       "arm: the operator confirms each move), look from each with both cameras, then return to the "
                       "viewing pose. Use it when an object is not found from the normal view, or to take stock of "
                       "the table. Slower than refresh_view. Optional extra words to look for, e.g. ['red ball'].",
        "input_schema": _schema({"look_for": {"type": "array", "items": {"type": "string"},
                                              "description": "extra object descriptions to detect; [] for none"}},
                                ["look_for"]),
    },
    {
        "name": "go_home",
        "description": "Move the arm to its home pose (gripper down, out over the table, clear of objects). Use it "
                       "when a task is done or the operator asks the arm to go home.",
        "input_schema": _schema({}, []),
    },
]
TOOL_NAMES = {t["name"] for t in TOOL_SPECS}


def position_hint(x: float, y: float, reach=None) -> str:
    """BASE x forward, y left -> words, e.g. '14 cm out, a little left'. No reach verdict: whether the arm
    gets there is the safety layer's call at motion time (workspace box, the station.yaml work area)."""
    r = math.hypot(x, y)
    side = "straight ahead" if abs(y) < 0.02 else ("a little " if abs(y) < 0.05 else "") + ("left" if y > 0 else "right")
    return f"{r * 100:.0f} cm out, {side}"


def obs_from_row(o: dict):
    """An ObjectObs good enough for grasp planning, from an object-memory row."""
    from robot_pick.perception.objects import ObjectObs

    obb = o["obb"] or {}
    h = obb.get("height", 0.0)
    return ObjectObs(o["label"], o["confidence"] or 0.0, (0.0, 0.0, 0.0, 0.0), np.array(o["position"], float),
                     float(o["top_z"]), (obb.get("length", 0.0), obb.get("width", 0.0), h), obb.get("yaw", 0.0),
                     tuple(o["mean_hsv"] or (0.0, 0.0, 0.0)), o["colour"], 0, table_z=float(o["top_z"]) - h)


@dataclass
class _Plan:
    object_id: int
    label: str
    obs: object
    made: float


class RobotTools:
    """The cameras, object memory and arm behind the tools. Scene and arm start on first use."""

    def __init__(self, cfg: dict, *, real: bool = False, backend: str | None = None, live: bool = True, db=None):
        self.cfg, self.real, self.backend, self.live = cfg, real, backend, live
        self._scene = None
        self._safe = None
        self._db = db
        self.plans: dict[str, _Plan] = {}
        self.held: dict | None = None  # what the jaws hold and where it was picked: for put_down
        self.last_frame: str | None = None
        self.n_looks = 0  # observations so far: the viewer reloads its pictures when this changes
        self.last_move: str | None = None  # SafeArm's description of the last planned move
        self.awaiting_go: dict | None = None  # a real move waiting for 'go' in the terminal (shown by the API)
        self.last_depth: str | None = None  # colour depth map of the last look
        self.last_anaglyph: str | None = None  # left (blue) + right (red) of the last look
        self.confirm_fn = None  # how 'go' is asked (default: input() on this thread; `serve` asks on its main thread)
        self.auto = False  # real moves run without asking for 'go' (`serve --real --auto`)
        from robot_pick.app.models import LoadProgress
        from robot_pick.arm.work_area import load_work_area

        self.loading = LoadProgress()  # cameras + models: GET /model/progress
        self._load_lock = threading.Lock()
        self._load_thread: threading.Thread | None = None
        self.work_area = load_work_area(cfg)  # station.yaml work-area (None: no sphere)
        self.rerun_open = False  # the Rerun viewer was opened: draw each planned path there

    # -- plumbing ------------------------------------------------------------------------------

    @property
    def scene(self):
        """Cameras, depth model, detector: loaded on first use (or earlier by load_models), once."""
        if self._scene is None:
            self.load_models(wait=True)
            if self._scene is None:
                raise RuntimeError(f"loading the cameras and models failed: {self.loading.error}")
        return self._scene

    def load_models(self, wait: bool = False) -> dict:
        """Start loading the scene (cameras, depth model, detector) in the background unless it is loaded or
        loading; wait=True blocks until it is done. Returns the progress (GET /model/progress)."""
        with self._load_lock:
            if self._scene is None and (self._load_thread is None or not self._load_thread.is_alive()):
                self.loading.start(self.backend or self.cfg["detect"]["backend"])
                self._load_thread = threading.Thread(target=self._load_scene, daemon=True, name="model-load")
                self._load_thread.start()
            t = self._load_thread
        if wait and t is not None:
            t.join()
        return self.loading.snapshot()

    def _load_scene(self) -> None:
        from robot_pick.app.scene import Scene

        try:
            scene = Scene(self.cfg, backend=self.backend, live=self.live, progress=self.loading.stage)
        except BaseException as e:
            self.loading.fail(e)
            return
        self._db = scene.db
        self._scene = scene
        self.loading.finish()

    @property
    def safe(self):
        if self._safe is None:
            from robot_pick.app.scene import _safe

            self._safe = _safe(self.cfg, self.real)
            self._safe.auto = self.auto
            self._safe.work_area = self.work_area
            self._safe.on_path = self._draw_path
            terminal_confirm, terminal_out = self.confirm_fn or self._safe.confirm, self._safe.out

            def out(msg: str) -> None:  # also remember it: the viewer shows what the 'go' is for
                terminal_out(msg)
                self.last_move = msg

            def confirm(prompt: str) -> str:
                self.awaiting_go = {"move": self.last_move, "prompt": prompt.strip(), "since": time.time()}
                try:
                    return terminal_confirm(prompt)
                finally:
                    self.awaiting_go = None

            self._safe.out, self._safe.confirm = out, confirm
        return self._safe

    @property
    def db(self):
        if self._db is None:
            from robot_pick.memory.db import ObjectDB

            self._db = ObjectDB()
        return self._db

    def _draw_path(self, path: dict) -> None:
        """SafeArm.on_path: the planned path into the open Rerun viewer."""
        if self.rerun_open and self._safe is not None:
            from robot_pick.app import viz

            viz.log_motion(path, list(self._safe.paths))

    def launch_rerun(self) -> dict:
        """Open the Rerun viewer on this computer (or reuse an open one) and fill it: table, reach, the last
        observation, every later one, and the arm twin following the real arm. Not an agent tool."""
        import threading

        from robot_pick.app import viz

        was_open = viz._viewer_running()
        viz.init(self.cfg["viz"]["rerun_app_id"], spawn=True, save=None)
        viz.hello()
        viz.log_work_area(self.work_area)
        if self._safe is not None:
            viz.log_motion(self._safe.current_path(), list(self._safe.paths))
        self.rerun_open = True
        scene = self.scene
        scene.rerun = True
        if scene.last_log is not None:
            scene._log_rerun(*scene.last_log)
        if getattr(self, "_twin_thread", None) is None or not self._twin_thread.is_alive():
            from robot_pick.kin.urdf_model import RobotModel

            api = self.cfg["arm_api"]["url"].replace("localhost", "127.0.0.1")
            base = api.rsplit("/api/", 1)[0]
            twin = viz.ArmTwin(RobotModel.from_api(base), base)

            def follow():
                while True:
                    try:
                        s = self._scene.arm.state()  # the current robot's arm, also after a switch
                        twin.log(s.q, f"z {s.tcp[2, 3] * 100:.1f} cm")
                    except Exception:
                        pass  # arm API briefly away: keep trying
                    time.sleep(0.1)

            self._twin_thread = threading.Thread(target=follow, daemon=True, name="rerun-arm-twin")
            self._twin_thread.start()
        return {"ok": True, "viewer": "already open" if was_open else "opened",
                "observation_logged": scene.last_log is not None, "arm_twin": True,
                "work_area": self.work_area is not None, "motion_path": True,
                "note": "the viewer runs on the computer that runs robot-pick serve"}

    def close(self) -> None:
        if self._scene is not None:
            self._scene.close()

    # -- robot profiles ------------------------------------------------------------------------

    def robots(self) -> dict:
        """Every robot profile in config.yaml: which is active, whose arm is connected and calibrated, and
        which of its camera calibration files exist (GET /robots)."""
        from robot_pick import ROOT, connected_arms

        arms = connected_arms(self.cfg)
        by_id = {a["id"]: a for a in arms or []}
        out = []
        for name, p in (self.cfg.get("robots") or {}).items():
            arm = by_id.get(str(p["arm_id"]))
            d = (ROOT / p.get("calib_dir", f"calib/{name}")).resolve()
            out.append({"name": name, "description": p.get("description", ""), "arm_id": str(p["arm_id"]),
                        "active": name == self.cfg.get("robot"), "connected": arm is not None,
                        "arm_role": None if arm is None else arm.get("role"),
                        "arm_role_source": None if arm is None else arm.get("role_source", "voltage"),
                        "arm_calibrated": None if arm is None else bool(arm.get("calibrated")),
                        "uncalibrated_motors": None if arm is None else arm.get("uncalibrated_motors"),
                        "calib_dir": str(d),
                        "calibration": {k: (d / f).is_file() for k, f in
                                        (("stereo", "stereo.npz"), ("hand_eye", "hand_eye.npz"), ("self_mask", "self_mask.npz"))}})
        return {"ok": True, "active": self.cfg.get("robot"), "setting": self.cfg.get("robot_setting"),
                "arm_api_answering": arms is not None, "robots": out}

    def switch_robot(self, name: str, preload: bool = True) -> dict:
        """Make robot profile `name` the active one: its arm, cameras, calibration and object memory. Closes
        the cameras and forgets open plans and pictures; refused while the jaws hold something."""
        from robot_pick import load_config

        if self.held:
            return {"ok": False, "error": f"holding the {self.held['label']}: put it down before switching robots"}
        try:
            cfg = load_config(robot=name)
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        if self._scene is not None:
            self._scene.close()
        if self._load_thread is not None and self._load_thread.is_alive():
            self._load_thread.join()  # a load in progress finishes first, then is dropped
            if self._scene is not None:
                self._scene.close()
        from robot_pick.app.models import LoadProgress

        self.cfg = cfg
        self._scene = self._safe = self._db = None
        self._load_thread = None
        self.loading = LoadProgress()
        self.plans.clear()
        self.last_frame = self.last_depth = self.last_anaglyph = None
        self.n_looks += 1  # the page reloads its pictures (none yet for this robot)
        if preload:
            self.load_models()
        return {"ok": True, "robot": name, "arm_id": cfg["arm_api"]["arm_id"], "calib_dir": cfg["calib_dir"],
                "loading": preload}

    def call(self, name: str, args: dict | None = None) -> dict:
        """Run a tool by name. Never raises for bad input or a failed step: returns {ok: false, error}."""
        args = args or {}
        if name not in TOOL_NAMES:
            return {"ok": False, "error": f"unknown tool {name!r}; tools: {sorted(TOOL_NAMES)}"}
        spec = next(t for t in TOOL_SPECS if t["name"] == name)["input_schema"]
        missing = [k for k in spec["required"] if k not in args]
        extra = [k for k in args if k not in spec["properties"]]
        if missing or extra:
            return {"ok": False, "error": f"{name}: missing {missing}, unexpected {extra}"}
        try:
            return getattr(self, name)(**args)
        except Exception as e:  # a tool failing must not kill the server or the agent loop
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def _entry(self, o: dict, now: float) -> dict:
        obb = o["obb"] or {}
        return {"id": o["id"], "label": o["label"], "colour": o["colour"], "status": o["status"],
                "age_s": round(now - o["last_seen"]), "confidence": round(o["confidence"] or 0.0, 2),
                "position_hint": position_hint(o["x"], o["y"]),
                "size_cm": [round(obb.get(k, 0.0) * 100, 1) for k in ("length", "width", "height")],
                "position_cm": [round(o["x"] * 100, 1), round(o["y"] * 100, 1), round(o["top_z"] * 100, 1)]}

    # -- tools ---------------------------------------------------------------------------------

    def describe_scene(self) -> dict:
        now = time.time()
        objs = self.db.list(include_gone=False)
        if not objs:
            return {"ok": True, "text": "I don't remember any objects yet; refresh_view looks at the table.",
                    "objects": []}
        parts = [f"#{o['id']} {o['colour'] + ' ' if o['colour'] and o['colour'] not in o['label'] else ''}{o['label']} ({o['status']}, "
                 f"{position_hint(o['x'], o['y'])})" for o in objs[:10]]
        return {"ok": True, "text": "; ".join(parts), "objects": [self._entry(o, now) for o in objs[:10]],
                "holding": self.held["label"] if self.held else None}

    def find_objects(self, query: str) -> dict:
        now = time.time()
        found = self.db.find(query, include_gone=True) if query.strip() else self.db.list(include_gone=True)
        order = {s: i for i, s in enumerate(STATUSES)}
        found.sort(key=lambda o: (order[o["status"]], -o["last_seen"]))
        return {"ok": True, "query": query, "objects": [self._entry(o, now) for o in found[:5]]}

    def refresh_view(self, look_for: list[str]) -> dict:
        from robot_pick.app.scene import go_view

        if self.real:
            m = go_view(self.cfg, self.safe)
            if not m.get("ok"):
                return {"ok": False, "error": f"could not move to the viewing pose: {m.get('status')}"}
        return self._look_report(look_for, moved_to_view=self.real)

    def look(self, look_for: list[str]) -> dict:
        """Look from where the arm is: no motion, and no arm needed for the pictures and depth."""
        return self._look_report(look_for, moved_to_view=False)

    def _look_report(self, look_for: list[str], *, moved_to_view: bool) -> dict:
        from robot_pick.app.scene import _prompts

        before = {o["id"]: o["status"] for o in self.db.list(include_gone=True)}
        r = self._look(_prompts(self.cfg, look_for))
        now = time.time()
        after = {o["id"]: o for o in self.db.list(include_gone=True)}
        seen = sorted({oid for oid, _ in r["objects"]})
        new = [oid for oid in seen if oid not in before]
        missing = [oid for oid, st in before.items() if st == "present" and after[oid]["status"] != "present"]
        return {"ok": True, "moved_to_view": moved_to_view,
                "positions": r.get("no_pose") is None, "no_positions_because": r.get("no_pose"),
                "detections": [{"camera": cam, "label": d.label, "score": round(float(d.score), 2),
                                "box": [int(v) for v in d.box], "stored": o is not None,
                                **({} if o is not None or not why else {"why_not_stored": why})}
                               for (cam, d, o), why in zip(r["detections"],
                                                           r.get("why_not_stored") or [""] * len(r["detections"]))],
                "seen": [self._entry(after[i], now) for i in seen],
                "new_ids": new,
                "missing": [self._entry(after[i], now) for i in missing],
                "frame": self.last_frame}

    def _look(self, prompts: list[str]) -> dict:
        from robot_pick.app.scene import print_observation

        r = self.scene.observe(prompts)
        self.n_looks += 1
        print_observation(r)
        self.last_frame = str(r["frame"])
        self.last_depth, self.last_anaglyph = str(r["depth_image"]), str(r["anaglyph_image"])
        return r

    def scan_poses(self) -> list[tuple[str, np.ndarray]]:
        """The view pose swung around the base: same radius and height, jaws turned with it so the cameras
        keep looking outward. config scan.angles_deg."""
        from robot_pick.arm.driver import down

        x, y, z, yaw = self.cfg["poses"]["view"]
        r, a0 = math.hypot(x, y), math.atan2(y, x)
        out = []
        for deg in self.cfg.get("scan", {}).get("angles_deg", [-40, -20, 0, 20, 40]):
            a = a0 + math.radians(deg)
            out.append((f"{deg:+.0f} deg", down(r * math.cos(a), r * math.sin(a), z, yaw + math.radians(deg))))
        return out

    def scan_workspace(self, look_for: list[str]) -> dict:
        from robot_pick.app.scene import _prompts, go_view

        prompts = _prompts(self.cfg, look_for)
        before = {o["id"] for o in self.db.list(include_gone=True)}
        views, seen = [], set()
        for name, T in self.scan_poses():
            m = self.safe.move_to(T, label=f"scan view {name}")
            if not m.get("ok"):
                views.append({"view": name, "looked": False, "reason": str(m.get("status"))})
                if m.get("status") == "cancelled":
                    break  # the operator said no: stop the scan, do not ask for the next one
                continue
            if not self.real and views and any(v["looked"] for v in views):
                # simulated motion: the cameras did not move, another look would see the same thing
                views.append({"view": name, "looked": False, "reason": "simulated move (cameras did not move)"})
                continue
            r = self._look(prompts)
            ids = sorted({oid for oid, _ in r["objects"]})
            seen.update(ids)
            views.append({"view": name, "looked": True, "objects": ids, "frame": str(r["frame"])})
        back = go_view(self.cfg, self.safe)
        now = time.time()
        objs = {o["id"]: o for o in self.db.list(include_gone=True)}
        return {"ok": any(v["looked"] for v in views), "simulated": not self.real, "views": views,
                "back_at_view_pose": bool(back.get("ok")),
                "seen": [self._entry(objs[i], now) for i in sorted(seen) if i in objs],
                "new_ids": sorted(seen - before)}

    def go_home(self) -> dict:
        from robot_pick.arm.driver import down

        x, y, z, yaw = self.cfg["poses"]["home"]
        # blocked from an awkward pose (elbow on the other side, arm stretched out): a checked route to the
        # ready pose first, then home from there
        r = self.safe.move_to(down(x, y, z, yaw), label="home", recover=True)
        return {"ok": bool(r.get("ok")), "simulated": not self.real,
                **({} if r.get("ok") else {"error": f"could not go home: {r.get('status')} {r.get('problems', '')}".strip()})}

    def reset_memory(self) -> dict:
        """Forget every object and observation, open plans, and the 3D view. Not an agent tool."""
        self.db.clear()
        self.plans.clear()
        if self._scene is not None:
            self._scene.last_log = None
            if self._scene.rerun:
                import rerun as rr

                for path in ("world/scene", "world/objects", "world/camera"):
                    rr.log(path, rr.Clear(recursive=True))
        return {"ok": True, "objects": 0, "rerun_cleared": bool(self._scene is not None and self._scene.rerun),
                "note": "the arm and what the jaws hold are unchanged"}

    def plan_grasp(self, object_id: int) -> dict:
        from robot_pick.app.scene import _yaw
        from robot_pick.planning.grasp import plan_grasp

        o = self.db.get(object_id)
        if o is None:
            return {"ok": False, "error": f"no object #{object_id}"}
        if o["status"] == "gone":
            return {"ok": False, "error": f"#{object_id} is gone (looked where it was, not there): refresh_view"}
        obs = obs_from_row(o)
        g = plan_grasp(obs, _yaw(self.cfg), self.cfg["grasp"])
        feasible, reason = g.ok, g.reason  # no reach band: the safety layer checks every move it leads to
        pid = f"p{len(self.plans) + 1}"
        if feasible:
            self.plans[pid] = _Plan(object_id, o["label"], obs, time.time())
        return {"ok": True, "plan_id": pid if feasible else None, "feasible": feasible, "reason": reason,
                "object": f"#{object_id} {o['label']}", "status": o["status"],
                "jaw_turn_deg": round(math.degrees(g.yaw)), "open_fraction": round(g.open_frac, 2),
                "width_across_jaws_cm": round(g.width_m * 100, 1),
                "note": "the plan is redone from a close look above the object when it is executed"}

    def execute(self, plan_id: str) -> dict:
        from robot_pick.app.scene import _yaw, approach_and_refine, grasp_and_lift
        from robot_pick.planning.grasp import grasp_yaw

        p = self.plans.pop(plan_id, None)
        if p is None:
            return {"ok": False, "error": f"no plan {plan_id!r} (plans are used once): call plan_grasp"}
        if self.held:
            return {"ok": False, "error": f"already holding the {self.held['label']}: put_down first"}
        if time.time() - p.made > 300:
            return {"ok": False, "error": "plan older than 5 minutes: refresh_view and plan again"}
        o1 = p.obs
        yaw = grasp_yaw(o1.yaw, o1.size[0], o1.size[1], _yaw(self.cfg))
        fr = approach_and_refine(self.cfg, self.safe, self.scene, p.label, o1, yaw=yaw, real=self.real)
        if not fr["ok"]:
            return {"ok": False, "picked": False, "error": fr["reason"]}
        res = grasp_and_lift(self.cfg, self.safe, fr["close"], fr["yaw"], query=p.label, real=self.real,
                             backend=self.scene.cfg["detect"]["backend"], shift_m=fr["shift_m"])
        plan = res["plan"]
        if res["picked"]:
            self.held = {"label": p.label, "object_id": p.object_id, "x": plan.x, "y": plan.y,
                         "z": plan.z_grasp, "yaw": plan.yaw, "open": plan.open_frac}
        shift = fr["shift_m"]
        return {"ok": res["ok"], "picked": res["picked"], "simulated": not self.real,
                "reason": res["reason"] or None, "stopped_at": res["stopped_at"],
                "close_look_moved_estimate_cm": None if shift != shift else round(shift * 100, 1),
                "jaws_closed_mm": None if res["closed_mm"] is None else round(res["closed_mm"]),
                "jaws_after_lift_mm": None if res["after_lift_mm"] is None else round(res["after_lift_mm"])}

    def put_down(self) -> dict:
        from robot_pick.arm.driver import down

        if not self.held:
            return {"ok": False, "error": "not holding anything I picked"}
        h, safe, z_view = self.held, self.safe, self.cfg["poses"]["view"][2]
        steps = [("above", lambda: safe.move_to(down(h["x"], h["y"], z_view, h["yaw"]), label="above where it was")),
                 ("lower", lambda: safe.move_to(down(h["x"], h["y"], h["z"] + 0.005, h["yaw"]), label="lower it")),
                 ("open", lambda: safe.gripper(max(h["open"], 0.5))),
                 ("lift", lambda: safe.move_to(down(h["x"], h["y"], z_view, h["yaw"]), label="lift away"))]
        for name, step in steps:
            r = step()
            if not r.get("ok"):
                return {"ok": False, "error": f"stopped at '{name}': {r.get('status')}"}
            if name == "open":
                self.held = None
        return {"ok": True, "put_down": h["label"]}
