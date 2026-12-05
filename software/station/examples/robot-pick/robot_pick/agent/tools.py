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
                       "was last seen, confidence, a position hint in words, and whether the arm can reach it.",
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
TOOL_NAMES = {t["name"] for t in TOOL_SPECS}


def position_hint(x: float, y: float, reach: tuple[float, float]) -> str:
    """BASE x forward, y left -> words, e.g. '14 cm out, a little left, within reach'."""
    r = math.hypot(x, y)
    side = "straight ahead" if abs(y) < 0.02 else ("a little " if abs(y) < 0.05 else "") + ("left" if y > 0 else "right")
    lo, hi = reach
    where = "within reach" if lo <= r <= hi else ("too close to the base" if r < lo else "too far to reach")
    return f"{r * 100:.0f} cm out, {side}, {where}"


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
        self.last_depth: str | None = None  # colour depth map of the last look
        self.last_anaglyph: str | None = None  # left (blue) + right (red) of the last look

    # -- plumbing ------------------------------------------------------------------------------

    @property
    def scene(self):
        if self._scene is None:
            from robot_pick.app.scene import Scene

            self._scene = Scene(self.cfg, backend=self.backend, live=self.live)
            self._db = self._scene.db
        return self._scene

    @property
    def safe(self):
        if self._safe is None:
            from robot_pick.app.scene import _safe

            self._safe = _safe(self.cfg, self.real)
        return self._safe

    @property
    def db(self):
        if self._db is None:
            from robot_pick.memory.db import ObjectDB

            self._db = ObjectDB()
        return self._db

    def launch_rerun(self) -> dict:
        """Open the Rerun viewer on this computer (or reuse an open one) and fill it: table, reach, the last
        observation, every later one, and the arm twin following the real arm. Not an agent tool."""
        import threading

        from robot_pick.app import viz

        was_open = viz._viewer_running()
        viz.init(self.cfg["viz"]["rerun_app_id"], spawn=True, save=None)
        viz.hello()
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
                        s = scene.arm.state()
                        twin.log(s.q, f"z {s.tcp[2, 3] * 100:.1f} cm")
                    except Exception:
                        pass  # arm API briefly away: keep trying
                    time.sleep(0.1)

            self._twin_thread = threading.Thread(target=follow, daemon=True, name="rerun-arm-twin")
            self._twin_thread.start()
        return {"ok": True, "viewer": "already open" if was_open else "opened",
                "observation_logged": scene.last_log is not None, "arm_twin": True,
                "note": "the viewer runs on the computer that runs robot-pick serve"}

    def close(self) -> None:
        if self._scene is not None:
            self._scene.close()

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
        reach = tuple(self.cfg["touch"]["reach_r_m"])
        obb = o["obb"] or {}
        r = math.hypot(o["x"], o["y"])
        return {"id": o["id"], "label": o["label"], "colour": o["colour"], "status": o["status"],
                "age_s": round(now - o["last_seen"]), "confidence": round(o["confidence"] or 0.0, 2),
                "position_hint": position_hint(o["x"], o["y"], reach),
                "reachable": reach[0] <= r <= reach[1],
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
                 f"{position_hint(o['x'], o['y'], tuple(self.cfg['touch']['reach_r_m']))})" for o in objs[:10]]
        return {"ok": True, "text": "; ".join(parts), "objects": [self._entry(o, now) for o in objs[:10]],
                "holding": self.held["label"] if self.held else None}

    def find_objects(self, query: str) -> dict:
        now = time.time()
        found = self.db.find(query, include_gone=True) if query.strip() else self.db.list(include_gone=True)
        order = {s: i for i, s in enumerate(STATUSES)}
        found.sort(key=lambda o: (order[o["status"]], -o["last_seen"]))
        return {"ok": True, "query": query, "objects": [self._entry(o, now) for o in found[:5]]}

    def refresh_view(self, look_for: list[str]) -> dict:
        from robot_pick.app.scene import _prompts, go_view

        if self.real:
            m = go_view(self.cfg, self.safe)
            if not m.get("ok"):
                return {"ok": False, "error": f"could not move to the viewing pose: {m.get('status')}"}
        before = {o["id"]: o["status"] for o in self.db.list(include_gone=True)}
        r = self.scene.observe(_prompts(self.cfg, look_for))
        from robot_pick.app.scene import print_observation

        print_observation(r)
        self.last_frame = str(r["frame"])
        self.last_depth, self.last_anaglyph = str(r["depth_image"]), str(r["anaglyph_image"])
        now = time.time()
        after = {o["id"]: o for o in self.db.list(include_gone=True)}
        seen = sorted({oid for oid, _ in r["objects"]})
        new = [oid for oid in seen if oid not in before]
        missing = [oid for oid, st in before.items() if st == "present" and after[oid]["status"] != "present"]
        return {"ok": True, "moved_to_view": self.real,
                "seen": [self._entry(after[i], now) for i in seen],
                "new_ids": new,
                "missing": [self._entry(after[i], now) for i in missing],
                "frame": self.last_frame}

    def plan_grasp(self, object_id: int) -> dict:
        from robot_pick.app.scene import _yaw
        from robot_pick.planning.grasp import plan_grasp

        o = self.db.get(object_id)
        if o is None:
            return {"ok": False, "error": f"no object #{object_id}"}
        if o["status"] == "gone":
            return {"ok": False, "error": f"#{object_id} is gone (looked where it was, not there): refresh_view"}
        reach = tuple(self.cfg["touch"]["reach_r_m"])
        r = math.hypot(o["x"], o["y"])
        obs = obs_from_row(o)
        g = plan_grasp(obs, _yaw(self.cfg), self.cfg["grasp"])
        feasible, reason = g.ok, g.reason
        if not reach[0] <= r <= reach[1]:
            feasible, reason = False, f"{position_hint(o['x'], o['y'], reach)} (reach {reach[0] * 100:.0f}-{reach[1] * 100:.0f} cm)"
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
