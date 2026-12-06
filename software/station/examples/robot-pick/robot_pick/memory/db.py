"""Object database v1: SQLite, all positions in BASE (metres).

objects: one row per physical object we believe in.
observations: append-only, one row per located detection.

Association: an observation updates the nearest object with the same label (and the same colour,
when both have one) whose last position is within `assoc_m` in xy and which is not gone; otherwise
it creates an object. Positions take the latest observation (objects get moved; no averaging).

Status (the cut-list version: last_seen plus "was it in view"):
  present     seen in the latest observation round
  remembered  not seen in the latest round, but it was out of view or hidden (or missed only once)
  gone        missed `gone_after` rounds in a row while it should have been visible
CLIP embeddings are not computed (column kept, NULL); colour comes from HSV.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np

from robot_pick import robot_data_path
from robot_pick.perception.detect import split_query



SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    caption TEXT,
    embedding BLOB,
    mean_hsv TEXT,
    colour TEXT,
    x REAL, y REAL, z REAL,
    top_z REAL,
    obb TEXT,                -- {"length", "width", "height", "yaw"} m / rad
    first_seen REAL,
    last_seen REAL,
    last_checked_absent REAL,
    misses INTEGER DEFAULT 0,
    status TEXT CHECK (status IN ('present', 'remembered', 'gone')),
    confidence REAL,
    mobility_class TEXT DEFAULT 'movable',
    n_obs INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id INTEGER REFERENCES objects(id),
    t REAL, label TEXT, score REAL,
    x REAL, y REAL, z REAL, top_z REAL,
    obb TEXT, colour TEXT, mean_hsv TEXT,
    n_points INTEGER,
    camera TEXT              -- T_base_cam (4x4 nested list) of the view
);
"""

COLUMNS = ["id", "label", "caption", "colour", "x", "y", "z", "top_z", "obb", "mean_hsv", "first_seen",
           "last_seen", "last_checked_absent", "misses", "status", "confidence", "n_obs"]


class ObjectDB:
    def __init__(self, path: Path | str | None = None, assoc_m: float = 0.03, gone_after: int = 2):
        path = path or robot_data_path("objects.db")  # each robot remembers its own table
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # the API server calls from worker threads, one at a time (it holds a lock): share the connection
        self.con = sqlite3.connect(str(path), check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)
        self.assoc_m, self.gone_after = assoc_m, gone_after

    # -- writing -------------------------------------------------------------------------------

    def record(self, observations, *, t: float | None = None, should_see=None, camera: np.ndarray | None = None) -> list[int]:
        """One observation round. observations: located ObjectObs. should_see(xyz) -> bool tells
        whether an object at xyz was in view (and not hidden) this round; None = unknown (no
        absence evidence). Returns the object id of each observation, in order."""
        t = time.time() if t is None else t
        ids, matched = [], set()
        for o in observations:
            oid = self._associate(o, exclude=matched)
            obb = json.dumps({"length": o.size[0], "width": o.size[1], "height": o.size[2], "yaw": o.yaw})
            x, y, z = (float(v) for v in o.centroid)
            if oid is None:
                cur = self.con.execute(
                    "INSERT INTO objects (label, colour, x, y, z, top_z, obb, mean_hsv, first_seen, last_seen, "
                    "misses, status, confidence, n_obs) VALUES (?,?,?,?,?,?,?,?,?,?,0,'present',?,1)",
                    (o.label, o.colour, x, y, z, o.top_z, obb, json.dumps(o.hsv_mean), t, t, o.score))
                oid = cur.lastrowid
            else:
                self.con.execute(
                    "UPDATE objects SET colour=COALESCE(?, colour), x=?, y=?, z=?, top_z=?, obb=?, mean_hsv=?, "
                    "last_seen=?, misses=0, status='present', confidence=0.7*confidence+0.3*?, n_obs=n_obs+1 "
                    "WHERE id=?", (o.colour, x, y, z, o.top_z, obb, json.dumps(o.hsv_mean), t, o.score, oid))
            matched.add(oid)
            ids.append(oid)
            self.con.execute(
                "INSERT INTO observations (object_id, t, label, score, x, y, z, top_z, obb, colour, mean_hsv, "
                "n_points, camera) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (oid, t, o.label, o.score, x, y, z, o.top_z, obb, o.colour, json.dumps(o.hsv_mean), o.n_points,
                 None if camera is None else json.dumps(np.asarray(camera).tolist())))
        for r in self.con.execute("SELECT id, x, y, z, misses, status FROM objects WHERE status != 'gone'").fetchall():
            if r["id"] in matched:
                continue
            if should_see is not None and should_see(np.array([r["x"], r["y"], r["z"]])):
                misses = r["misses"] + 1
                status = "gone" if misses >= self.gone_after else "remembered"
                self.con.execute("UPDATE objects SET misses=?, status=?, last_checked_absent=? WHERE id=?",
                                 (misses, status, t, r["id"]))
            elif r["status"] == "present":
                self.con.execute("UPDATE objects SET status='remembered' WHERE id=?", (r["id"],))
        self.con.commit()
        return ids

    def _associate(self, o, exclude: set[int]) -> int | None:
        best, best_d = None, self.assoc_m
        for r in self.con.execute("SELECT id, label, colour, x, y FROM objects WHERE status != 'gone' AND label = ?",
                                  (o.label,)).fetchall():
            if r["id"] in exclude or (o.colour and r["colour"] and o.colour != r["colour"]):
                continue
            d = math.hypot(r["x"] - o.centroid[0], r["y"] - o.centroid[1])
            if d < best_d:
                best, best_d = r["id"], d
        return best

    def clear(self) -> None:
        self.con.executescript("DELETE FROM observations; DELETE FROM objects;")
        self.con.commit()

    # -- reading -------------------------------------------------------------------------------

    def get(self, oid: int) -> dict | None:
        r = self.con.execute(f"SELECT {', '.join(COLUMNS)} FROM objects WHERE id=?", (oid,)).fetchone()
        return _row(r) if r else None

    def list(self, include_gone: bool = False) -> list[dict]:
        q = f"SELECT {', '.join(COLUMNS)} FROM objects"
        q += "" if include_gone else " WHERE status != 'gone'"
        q += " ORDER BY CASE status WHEN 'present' THEN 0 WHEN 'remembered' THEN 1 ELSE 2 END, last_seen DESC"
        return [_row(r) for r in self.con.execute(q).fetchall()]

    def find(self, query: str, include_gone: bool = False) -> list[dict]:
        """Objects matching a request like 'the red strawberry': every noun word in the label, and the
        colour (when asked) in the colour column or the label. Best first (present, then newest)."""
        colours, noun = split_query(query)
        words = noun.split()
        out = []
        for o in self.list(include_gone):
            label = o["label"].split()
            if words and not all(any(_singular(w) == _singular(lw) for lw in label) for w in words):
                continue
            if colours and not (colours & ({o["colour"]} | set(label))):
                continue
            out.append(o)
        return out

    def observations(self, oid: int) -> list[dict]:
        return [dict(r) for r in self.con.execute("SELECT * FROM observations WHERE object_id=? ORDER BY t", (oid,))]


def _singular(w: str) -> str:
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["obb"] = json.loads(d["obb"]) if d["obb"] else None
    d["mean_hsv"] = json.loads(d["mean_hsv"]) if d["mean_hsv"] else None
    d["position"] = np.array([d["x"], d["y"], d["z"]])
    return d


def describe(o: dict, now: float | None = None) -> str:
    now = time.time() if now is None else now
    age = now - o["last_seen"]
    obb = o["obb"] or {}
    return (f"#{o['id']:<3d} {o['label']:18s} {o['colour'] or '-':7s} {o['status']:10s} "
            f"({o['x'] * 100:5.1f}, {o['y'] * 100:5.1f}) cm  top {o['top_z'] * 100:4.1f} cm  "
            f"{obb.get('length', 0) * 100:.1f} x {obb.get('width', 0) * 100:.1f} cm  "
            f"seen {o['n_obs']}x, last {age:.0f} s ago  conf {o['confidence']:.2f}")
