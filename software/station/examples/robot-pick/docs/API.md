# robot-pick HTTP API reference

The picker API is `uv run robot-pick serve`, by default on `http://127.0.0.1:8030`. This page lists
every endpoint, what to send, what comes back, and how to use them together. The tools themselves
(what `find_objects`, `execute`… do) are described in [TOOLS.md](TOOLS.md).

## Starting it

```
uv run robot-pick serve                      # simulated motion (digital twin); cameras are real
uv run robot-pick serve --real               # real arm; every move waits for 'go' in this terminal
uv run robot-pick serve --real --auto        # real arm, moves run without asking (use POST /stop)
uv run robot-pick serve --backend yolo_world # another detector than config.yaml's detect.backend
uv run robot-pick serve --no-preload         # load cameras and models on the first call, not at startup
uv run robot-pick serve --port 8031
```

Run it from `software/station/examples/robot-pick`. It needs the Station (`:8889`) and the arm API
(`elrobot-ik-api`, `:8020`) running. At startup it loads the cameras, the stereo depth net and the
detector in the background. `GET /model/progress` shows how far it has got.

`./start-all.sh` starts the whole stack in order:
1. It rebuilds the viewer if its sources changed, since the Station embeds the build.
2. It starts the Station.
3. It starts the arm API and waits until the arm API is connected and sees an arm.
4. It starts the viewer dev server on `:5173`.
5. It runs `robot-pick serve` in the foreground of that terminal.

Default options: `--backend yolo_world --real`. `--sim` drops `--real`, and any other option, such
as `--auto` or `--robot elrobot-7v4`, is passed to `serve`. A component already running is reused.
The others log to `logs/` and stop when `serve` quits. `./start-all.sh --help` has the details.

## Conventions

- **Only on this machine.** The server listens on 127.0.0.1. Browsers may call it only from a page
  served by this machine (`localhost`, `127.0.0.1`, `[::1]`, any port); other origins get `403`.
  `curl` and scripts send no `Origin` header and are always allowed.
- **JSON in, JSON out.** POST bodies are JSON objects; send `{}` (or nothing) when there are no
  arguments. Every JSON answer has `"ok": true|false`, and failures carry `"error"`.
- **One thing at a time.** There is one arm and one camera pair. Tool calls, `/chat`, `/rerun`,
  `/reset` and `GET /objects` queue behind each other. The read-only status endpoints listed under
  "never wait" below answer at once, even while a tool runs.
- **Frame and units.** Positions are in the arm's BASE frame: origin on the base yaw axis at table
  level, X forward, Y left, Z up. Lengths are in metres (`_m`) unless the key says `_cm` or `_mm`;
  angles are radians (`_rad`) unless they say `_deg`. Times are Unix seconds.
- **Status codes.** `200` for every answer, including a failed pick (`ok: true, picked: false`).
  `400` for a bad body, `403` for a foreign web page, `404` for an unknown path or tool, and `409`
  for a chat message while Claude is still busy.

Never wait (safe to poll): `GET /status`, `/model`, `/model/progress`, `/motion/path`, `/work-area`,
`/chat`, `/tools`, `/frame.jpg`, `/depth.jpg`, `/anaglyph.jpg`, and `POST /stop`, `/model/load`,
`/autolook`, `/chat/reset`.

## Endpoints at a glance

| method | path | what it does |
|---|---|---|
| GET | `/` | plain-text help |
| GET | `/status` | mode, detector, what the jaws hold, busy, waiting for 'go', auto-look, chat, stop, models |
| GET | `/model` | which models are configured and loaded: detector, depth net, Claude |
| GET | `/model/progress` | loading progress: state, percent, current stage, seconds left, every stage |
| POST | `/model/load` | start loading now (in the background) |
| GET | `/motion/path` | the current planned arm path and the recent ones, with their status |
| GET | `/work-area` | the work-area sphere from the Station's `station.yaml` |
| GET | `/robots` | the robot profiles: which is active, arm connected and calibrated, camera calibration present |
| POST | `/robot` | switch to another robot profile |
| GET | `/tools` | the tool list with JSON input schemas |
| POST | `/tools/<name>` | run one tool |
| GET | `/objects` | the object memory |
| POST | `/chat` | send Claude a message; it runs the tools until done |
| GET | `/chat` | the conversation so far, with each tool step |
| POST | `/chat/reset` | start a new conversation |
| POST | `/stop` | hold the arm, stop the chat, refuse moves until the next request |
| POST | `/autolook` | look again and again from where the arm is (never moves it) |
| POST | `/rerun` | open the Rerun 3D viewer on this computer |
| POST | `/reset` | forget all objects and observations |
| GET | `/frame.jpg` `/depth.jpg` `/anaglyph.jpg` | the last pictures |

---

## Models

### `GET /model`: which models are loaded

```
curl http://127.0.0.1:8030/model
```

```json
{
 "ok": true,
 "state": "ready",
 "percent": 100,
 "detector": {"backend": "grounding_dino", "loaded": true, "model": "IDEA-Research/grounding-dino-tiny",
              "device": "cpu", "weights_on_disk": true},
 "depth": {"model": "crestereo", "size": "240x320", "loaded": true,
           "file": ".../models/crestereo/crestereo_combined_iter5_240x320.onnx",
           "providers": ["CPUExecutionProvider"]},
 "agent": {"model": "claude-sonnet-5-5", "started": false,
           "note": "Claude runs on Anthropic's API; it starts with the first chat message"}
}
```

- `detector.backend`: `grounding_dino`, `yolo_world` or `colour` (from `config.yaml detect.backend`,
  or `serve --backend`).
- `detector.model`: the Hugging Face id (Grounding DINO) or the weights file (YOLO-World); `null` for
  `colour`.
- `detector.device`: what it actually runs on. It is `null` until loaded.
- `detector.weights_on_disk`: `false` means the first load downloads the weights first (Grounding DINO
  ~700 MB).
- `depth.file` and `depth.providers`: the ONNX file and the ONNX Runtime providers in use, once
  loaded.
- `agent.model`: the Claude model the chat uses (`ANTHROPIC_MODEL`, default `claude-sonnet-5-5`).
  `started` turns true after the first chat message.

Before loading finishes, the same answer shows what is configured, with `loaded: false`.

### `GET /model/progress`: loading progress

```
curl http://127.0.0.1:8030/model/progress
```

```json
{
 "ok": true,
 "state": "loading",
 "progress": 0.38, "percent": 38,
 "backend": "grounding_dino",
 "stage": "detector", "stage_label": "object detector",
 "elapsed_s": 6.1, "remaining_s": 11.2,
 "estimate_from": "last load",
 "stages": [
  {"name": "arm", "label": "arm API connection (camera pose)", "state": "done", "seconds": 0.0, "expected_s": 0.0, "measured": true},
  {"name": "hand_eye", "label": "hand-eye calibration", "state": "done", "seconds": 0.01, "expected_s": 0.0, "measured": true},
  {"name": "depth", "label": "stereo depth model", "state": "done", "seconds": 1.22, "expected_s": 1.2, "measured": true},
  {"name": "detector", "label": "object detector", "state": "running", "seconds": null, "expected_s": 10.2, "measured": true, "elapsed_s": 4.9},
  {"name": "cameras", "label": "stereo cameras", "state": "pending", "seconds": null, "expected_s": 5.7, "measured": true},
  {"name": "memory", "label": "object memory", "state": "pending", "seconds": null, "expected_s": 0.0, "measured": true},
  {"name": "self_mask", "label": "self mask", "state": "pending", "seconds": null, "expected_s": 0.0, "measured": true}
 ],
 "notes": {},
 "error": null
}
```

- `state`:
  - `idle`: nothing has started it yet (`serve --no-preload`, before the first call).
  - `loading`
  - `ready`
  - `error`: `error` says why, and the stage that failed has `state: "failed"`.
- `progress` / `percent`: the finished stages, weighted by how long each took on the last load
  (stored in `data/model_load_times.json`, per detector backend), plus the running stage's share of
  its expected time. The running stage counts for at most 95 %, so the bar never claims to be done
  early. The first load on a machine uses rough defaults (`estimate_from: "defaults"`).
- `remaining_s`: the estimated seconds left, while loading.
- `notes.detector`: `"downloading the weights first (first use)"` when the weights are not on disk.
  The download is not measured in bytes; expect the detector stage to take longer then.

After an error, the next tool call or `POST /model/load` tries again (fix the cause first: arm API
not running, camera unplugged, a missing model file).

### `POST /model/load`: start loading now

```
curl -X POST http://127.0.0.1:8030/model/load
```

It starts loading in the background and returns the same body as `GET /model/progress` at once. It
does nothing if the models are loaded or already loading. `serve` calls it at startup unless
`--no-preload` is given. Every tool that needs the cameras waits for the load to finish.

**How to use them.** Show a progress bar by polling `GET /model/progress` every 0.5-1 s until
`state` is `ready` (or `error`), then show `GET /model` once:

```python
import json, time, urllib.request

API = "http://127.0.0.1:8030"
get = lambda p: json.load(urllib.request.urlopen(API + p))

while (p := get("/model/progress"))["state"] in ("idle", "loading"):
    if p["state"] == "idle":
        urllib.request.urlopen(urllib.request.Request(API + "/model/load", data=b"", method="POST"))
    print(f"{p['percent']:3d} %  {p['stage_label'] or ''}  ~{p['remaining_s'] or 0:.0f} s left")
    time.sleep(1)
print(p["error"] or get("/model")["detector"])
```

---

## Motion path

### `GET /motion/path`: the current planned arm path

Every arm move goes through the safety layer (`arm/safety.py` SafeArm). Each one that gets as far as
the check is recorded: the straight joint path the servos follow from the start to the goal, sampled
at 25 waypoints, and the tool point at each. Blocked moves are recorded too, with the reason. The
gripper alone opening or closing is not a path.

```
curl http://127.0.0.1:8030/motion/path
```

```json
{
 "ok": true, "frame": "BASE", "units": "m", "real": false,
 "current": {
  "id": 7, "label": "down to grasp height", "status": "reached", "ok": true, "real": false,
  "created_at": 1765000000.1, "updated_at": 1765000001.9,
  "problems": [],
  "target": {"position_m": [0.131, 0.018, 0.021], "matrix": [[1, 0, 0, 0.131], ["…4x4 tool pose…"]]},
  "gripper": null,
  "start": {"joints_rad": [0.13, -0.41, 0.95, 0.0, 0.62, 1.55, -1.43, 0.42], "tcp_m": [0.131, 0.018, 0.045]},
  "goal":  {"joints_rad": [0.13, -0.18, 0.99, 0.0, 0.79, 1.55, -1.43, 0.42], "tcp_m": [0.131, 0.018, 0.021]},
  "waypoints": [{"s": 0.0, "joints_rad": ["…8…"], "tcp_m": [0.131, 0.018, 0.045]}, "… 25 in all …"],
  "tcp_path_m": [[0.131, 0.018, 0.045], "…", [0.131, 0.018, 0.021]],
  "duration_s": 0.8, "max_joint_delta_deg": 13.2, "min_clearance_m": 0.019, "max_work_area_m": 0.133,
  "motion": {"status": "reached", "duration_ms": 0, "simulated": true}
 },
 "recent": ["… up to 19 earlier paths, oldest first, same shape …"],
 "work_area": {"shape": "sphere", "radius_m": 0.4, "center_m": [0, 0, 0], "frame": "BASE", "units": "m",
               "source": ".../software/station/bin/station/station.yaml"}
}
```

- `current` is the latest path; it is `null` before the first move, and while the arm has never been
  used in this run (the arm and safety layer start on the first move).
- `status` follows the move:
  - before it runs: `planned` → `waiting_for_go` (real arm without `--auto`) → `moving`
  - how it ended: `reached`, `stalled`, `timeout`, `held` (Ctrl+C / STOP during the move),
    `cancelled` (anything but 'go'), `blocked` (refused by a check; see `problems`) or `motor_fault`
  - `ok` is the check's verdict.
- `tcp_path_m`: the tool point's polyline, ready to draw (for example `rr.LineStrips3D`).
- `waypoints[i].joints_rad`: 8 motor angles: joints 1-7 and the gripper gear, as the arm API's
  `joint_angles_rad`. Feed them to forward kinematics to pose a twin of the arm along the path.
- `duration_s`: at the capped speed. `min_clearance_m`: the lowest link or tool point above the table
  on the way. `max_work_area_m`: the furthest the tool gets from the work-area centre (`null` without
  a work area).
- `id` increases with every new path and `updated_at` changes with every status. A poller redraws when
  `(current.id, current.updated_at)` changes.

### `GET /work-area`: the work-area sphere

```
curl http://127.0.0.1:8030/work-area
```

```json
{"ok": true, "work_area": {"shape": "sphere", "radius_m": 0.4, "center_m": [0.0, 0.0, 0.0],
  "frame": "BASE", "units": "m", "source": ".../software/station/bin/station/station.yaml"}}
```

Without a `work-area` in `station.yaml`: `{"ok": true, "work_area": null, "note": "no work-area in
station.yaml: only the workspace box applies"}`.

**Where it is set.** In the Station's config, `software/station/bin/station/station.yaml`:

```yaml
work-area:
  radius-m: 0.40              # metres, > 0
  center-m: [0.0, 0.0, 0.0]   # optional, BASE frame; default the base origin
```

robot-pick finds the file through `config.yaml`. It uses `station.config` if that is set, else
`station.data_dir` + `/station.yaml`. Restart `serve` after changing it.
- **A bad value** (radius ≤ 0, not a number, an unknown key) stops both Station and `serve` with an
  error. A limit is never switched off by a typo.
- **What it enforces.** The safety layer blocks any move whose target is outside the sphere, or whose
  path takes the tool further out than the sphere. A tool that starts outside may move back in, but
  never further out. The `config.yaml safety.workspace_box` still applies as well.
- **Choosing the radius.** The arm reaches ~0.52 m at most. The `ready` transit pose is ~0.35 m from
  the base origin, and the stretched-out zero pose ~0.39 m. Below 0.35 m, `go_home`'s detour through
  `ready` gets blocked.
- **Recovery route.** When a move to `home` or the view pose is blocked from an awkward pose, the arm
  goes to `ready` first. It takes a few checked moves: the tool travels the straight line to the
  `ready` tool point while the joints drift toward the `ready` pose. Each move is recorded as a path
  labelled `ready, on the way to home (1/2)` and so on. Waypoints may be outside the workspace box,
  but every path rule still holds: the sphere, table clearance, and joint turn.

### Seeing it in Rerun

`POST /rerun` opens the Rerun viewer on the computer running `serve` and fills it:

| entity | what |
|---|---|
| `world/work_area` | the work-area sphere above the table, as a light-blue wireframe, labelled with its radius |
| `world/motion/current` | the current path's tool polyline and waypoints, coloured by status (below) |
| `world/motion/target` | the current target point |
| `world/motion/recent` | earlier paths, grey |
| `world/arm` | the arm twin following the real arm (10 Hz) |
| `world/scene`, `world/objects`, `world/camera` | the last point cloud, object boxes and camera |

The path colours: blue = planned, yellow = waiting for 'go', cyan = moving, green = reached,
red = blocked, magenta = motor fault, orange = stalled, held or cancelled.

Once the viewer is open, every new path and every status change is drawn as it happens.

To draw from the API in your own Rerun app instead (another viewer, a recording, a notebook):

```python
import json, time, urllib.request
import rerun as rr

API = "http://127.0.0.1:8030"
get = lambda p: json.load(urllib.request.urlopen(API + p))

rr.init("picker_paths", spawn=True)
rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
if wa := get("/work-area")["work_area"]:
    rr.log("world/work_area", rr.Ellipsoids3D(centers=[wa["center_m"]], half_sizes=[[wa["radius_m"]] * 3],
                                              fill_mode=rr.components.FillMode.MajorWireframe), static=True)
seen = None
while True:
    m = get("/motion/path")
    p = m["current"]
    if p and (p["id"], p["updated_at"]) != seen:
        seen = (p["id"], p["updated_at"])
        rr.log("world/motion/current", rr.LineStrips3D([p["tcp_path_m"]], labels=[f"{p['label']}: {p['status']}"]))
        rr.log("world/motion/target", rr.Points3D([p["target"]["position_m"]], radii=0.006))
        rr.log("world/motion/recent", rr.LineStrips3D([q["tcp_path_m"] for q in m["recent"]], colors=[160, 160, 160]))
    time.sleep(0.5)
```

(`robot_pick.app.viz.log_work_area` and `log_motion` do the same with the hemisphere wireframe and
the status colours, if you import robot_pick.)

---

## Robots

Each robot has a profile in `config.yaml` under `robots:`. A profile holds its arm's bus serial and its
calibration folder: `stereo.npz`, `hand_eye.npz`, `self_mask.npz` and the capture images. It can also
override any other section, such as camera indices or `safety.min_supply_v`; what it leaves out is
shared. Each robot also keeps its own object memory, in `data/<robot>/objects.db`.

`serve` (and every command) picks the profile by `--robot NAME`, else by `robot:` in `config.yaml`.
`auto` means the profile whose arm the station sees; with no match, or the arm API down, it uses the
first profile.

### `GET /robots`

```json
{"ok": true, "active": "elrobot-7v4", "setting": "auto", "arm_api_answering": true,
 "robots": [
  {"name": "elrobot-12v", "description": "the original follower, 12 V servos", "arm_id": "5B8E113005",
   "active": false, "connected": false, "arm_calibrated": null, "uncalibrated_motors": null,
   "calib_dir": ".../calib/elrobot-12v", "calibration": {"stereo": true, "hand_eye": true, "self_mask": true}},
  {"name": "elrobot-7v4", "description": "the leader arm rebuilt as a follower (7.4 V servos)", "arm_id": "5B61037142",
   "active": true, "connected": true, "arm_calibrated": true, "uncalibrated_motors": [],
   "calib_dir": ".../calib/elrobot-7v4", "calibration": {"stereo": false, "hand_eye": false, "self_mask": false}}
 ]}
```

- `connected`, `arm_calibrated` and `uncalibrated_motors` come from the arm API at the time of the request.
- `calibration` says which camera calibration files exist in that robot's folder. A look needs
  `stereo` and `hand_eye`; `self_mask` is recommended.

### `POST /robot`

```
curl -X POST http://127.0.0.1:8030/robot -d '{"name": "elrobot-12v"}'
```

Switches to that robot's arm, cameras, calibration and object memory, then reloads the cameras and
models (unless `serve --no-preload`).
- **Cleared on the switch:** open plans, the pictures and the chat. They were about the other robot's
  table.
- **Paused, then resumed:** auto-look.
- **Refused with `409`:** while the jaws hold something (put it down first), while Claude is working,
  or for an unknown name.

The Robot Pick page shows the active robot in its header and can switch from there. Under the header,
a banner lists what the active robot still needs: its arm connected, its motors calibrated, or a
camera calibration command (with `--robot`) to run.

## Tools

### `GET /tools`

The eight tools with their descriptions and JSON input schemas (the ones Claude gets).

### `POST /tools/<name>`

Runs one tool; the body is its arguments. The result is the tool's JSON, always with `ok`.

```
curl -X POST http://127.0.0.1:8030/tools/refresh_view -d '{"look_for": ["red ball"]}'
curl -X POST http://127.0.0.1:8030/tools/find_objects -d '{"query": "red ball"}'
curl -X POST http://127.0.0.1:8030/tools/plan_grasp   -d '{"object_id": 3}'
curl -X POST http://127.0.0.1:8030/tools/execute      -d '{"plan_id": "p1"}'
curl -X POST http://127.0.0.1:8030/tools/put_down
curl -X POST http://127.0.0.1:8030/tools/go_home
```

| tool | body |
|---|---|
| `describe_scene` | `{}` |
| `find_objects` | `{"query": "red ball"}` (`""` = everything) |
| `refresh_view` | `{"look_for": ["red ball"]}` (`[]` = only config's prompts) |
| `look` | `{"look_for": []}`: look from wherever the arm is; never moves it. Pictures, depth and detections always; object positions only when the arm pose and the camera-on-gripper calibration are available (`positions`, `no_positions_because`) |
| `scan_workspace` | `{"look_for": []}` |
| `plan_grasp` | `{"object_id": 3}`. It returns `plan_id` when the grasp is feasible. |
| `execute` | `{"plan_id": "p1"}` (used once, valid 5 minutes) |
| `put_down` | `{}` |
| `go_home` | `{}` |

Missing or extra arguments return `ok: false` with what is wrong; an unknown tool returns `404`. A
moving tool on a real arm without `--auto` waits for 'go' in the terminal. `GET /status` shows
`awaiting_go` while it waits. Any tool call also ends a STOP. Details of each tool: [TOOLS.md](TOOLS.md).

### `GET /objects`

The object memory: the same as `find_objects` with `query: ""`.

## Chat with Claude

### `POST /chat`

```
curl -X POST http://127.0.0.1:8030/chat -d '{"message": "pick the red strawberry"}'
```

Claude runs the tools until it is done. The request returns when it is, with
`{"ok", "reply", "running", "events"}`.
- **Credentials.** It needs `ANTHROPIC_API_KEY` (or `ant auth login`) in the terminal that started
  `serve`. Without them it answers with `ok: false` and says how to fix it.
- **One message at a time.** A second message while Claude works gets `409`.
- **Ends a STOP.** A new message clears a previous STOP.

### `GET /chat`

`{"ok", "running", "events"}`: the conversation so far. Poll it every ~0.7 s while a message runs to
show the steps live. Event kinds:
- `user`: the operator's message.
- `claude`: text Claude says between steps.
- `tool`: a step, with `name`, `input`, `running`, then `ok` and `result`.
- `reply`: Claude's answer to the message.
- `error`: what went wrong.

### `POST /chat/reset`

Starts a new conversation (refused while one is running: STOP first).

## Safety and control

### `POST /stop`

```
curl -X POST http://127.0.0.1:8030/stop
```

It never waits for the running tool.
- It holds the arm where it is: every servo's goal becomes its present position, and torque stays on.
- It stops the chat after the current step.
- It refuses every move until the next `/tools/…` call or chat message, a failing pick's recovery
  lift included.

Returns `{"ok": true, "held": …}`, or `ok: false` with `HOLD FAILED: …` when the arm API cannot be
reached (then use `uv run robot-pick arm-hold`).

### `GET /status`

```json
{"ok": true, "real": false, "backend": "grounding_dino", "holding": null, "busy": false, "running": null,
 "frame": ".../observe_20261206-021500.jpg", "n_looks": 4, "awaiting_go": null,
 "autolook": {"enabled": false, "interval_s": null, "look_for": [], "count": 0, "last_ms": null,
              "last_at": null, "error": null},
 "auto": false, "chat_running": false, "stopped": false, "models": "ready"}
```

- `busy` / `running`: the tool, or `chat`, holding the arm and cameras.
- `awaiting_go`: `{move, prompt, since}` while a real move waits for 'go' in the terminal.
- `n_looks`: increases with every observation. Reload the pictures when it changes.
- `auto`: started with `--real --auto`.
- `stopped`: after `POST /stop`, until the next request.
- `models`: the loading state (`idle`, `loading`, `ready`, `error`; details in `/model/progress`).

### `POST /autolook`

```
curl -X POST http://127.0.0.1:8030/autolook -d '{"enabled": true, "interval_s": 1.0, "look_for": ["red ball"]}'
curl -X POST http://127.0.0.1:8030/autolook -d '{"enabled": false}'
```

Looks again and again from where the arm is; it never moves it. `interval_s: null` means as fast as
it can, about one look every 4-6 s, since stereo depth takes most of that. Tool calls, chat,
`/rerun` and `/reset` always go first. A missing `enabled` returns `400`.

### `POST /rerun`

Opens the Rerun viewer on the computer running `serve`, or reuses an open one, and fills it (see
"Seeing it in Rerun"). Returns `{"ok", "viewer": "opened"|"already open", "observation_logged",
"arm_twin", "work_area", "motion_path"}`.

### `POST /reset`

Forgets every object, observation and open plan, and clears the point cloud and objects in Rerun.
The arm does not move, and what the jaws hold is kept.

## Pictures

| path | what |
|---|---|
| `GET /frame.jpg` | the last labelled frame of this run, both cameras |
| `GET /depth.jpg` | the last depth map in colour (near red, far blue, no depth black) |
| `GET /anaglyph.jpg` | the last rectified pair overlaid: left blue, right red |

They are this run's only: before the first successful look after `serve` starts they return `404` (and the
page says "No observation yet"), never an older run's picture.

## A typical session

1. Start the Station, the arm API, then `uv run robot-pick serve --real --auto`.
2. Poll `GET /model/progress` until `ready` (about 17 s with Grounding DINO on the Intel Mac).
3. `POST /rerun` to watch it in 3D: the work area is drawn at once, paths as they are planned.
4. `POST /chat {"message": "pick the red strawberry"}`, and poll `GET /chat` to show the steps.
   Alternatively, call the tools yourself: `refresh_view` → `find_objects` → `plan_grasp` → `execute`.
5. `GET /motion/path` at any time for the current path; `POST /stop` to hold the arm.

## The mock

`npm run mock` in `software/station/clients/station-viewer` serves a simulated version of this API on
`:8030` with the same routes and shapes. Its model load takes a few seconds and walks through the same
stages. It has no kinematics: its paths are straight tool-point lines with `joints_rad: null`.
