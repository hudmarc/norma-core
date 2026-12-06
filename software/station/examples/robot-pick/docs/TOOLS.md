# Robot tools: Python, HTTP API, Claude agent

All three use the same eight tools (`robot_pick/agent/tools.py`). Objects are named by id. No tool
takes coordinates: the code works out all positions and grasps.

| tool | input | what it does |
|---|---|---|
| `describe_scene` | none | Summary of the remembered objects. Does not look again. |
| `find_objects` | `query` (`""` = all) | Up to 5 matches from memory, each with id, label, colour, status (present / remembered / gone), age, confidence, position in words and cm, and whether the arm can reach it. |
| `refresh_view` | `look_for` (list of extra words) | Moves to the view pose (real arm only) and runs detection on both cameras. Returns what it saw, what is new, what is missing, and the frame path. |
| `plan_grasp` | `object_id` | No motion. Returns a `plan_id` if feasible; otherwise why not: out of reach, wider than the jaws, flat or gone. |
| `execute` | `plan_id` | Moves above the object, looks again close up, grasps across the narrow side, lifts and checks the grip. Returns `picked` true/false and the reason. The close look only corrects the position: its height and size are never used below the first look's, and it is ignored entirely when it has far fewer 3D points or a much smaller footprint (stereo depth is unreliable that close). The jaws open at least 40 mm, and the hover stays at least 4.5 cm above the table. |
| `put_down` | none | Puts the held object back where it was picked, opens the jaws and lifts. |
| `scan_workspace` | `look_for` | Visits viewpoints around the base (`config scan.angles_deg`, default ±40° in 20° steps), looks from each, then returns to the view pose. With simulated motion it looks once (the cameras did not move). A cancelled move stops the scan. |
| `go_home` | none | Moves to the `home` pose. If the direct move is blocked from an awkward pose, it first goes to the `ready` transit pose, along a recovery route of a few checked moves when needed. One `go` covers the whole route. |

**Safety.** Motion is simulated (in the digital twin) unless the command has `--real`. With `--real`,
every move still asks for `go` in the terminal running the tools, and an HTTP request waits until
someone answers there. The cameras are always real.

In the `serve` terminal, Ctrl+C at a `go` prompt cancels that one move and the server keeps running.
During a move, Ctrl+C sends HOLD: the servos stay on where they are. Only when nothing is waiting or
moving does Ctrl+C stop the server, and the arm keeps its torque.

Before and after every real move, the servos are checked: an error flag (overload, overheat,
overcurrent, voltage), supply voltage under 10 V, or a motor that lost torque after the arm was
driven. Any of these stops the pick with `status: motor_fault` and the reason, and nothing more moves.
`uv run robot-pick arm-status` lists each motor's torque, voltage and error.

## Python

```python
from robot_pick.app.cli import load_config
from robot_pick.agent.tools import RobotTools

t = RobotTools(load_config(), real=False, backend="yolo_world")
t.call("refresh_view", {"look_for": ["red ball"]})
ball = t.call("find_objects", {"query": "red ball"})["objects"][0]
plan = t.call("plan_grasp", {"object_id": ball["id"]})
if plan["feasible"]:
    print(t.call("execute", {"plan_id": plan["plan_id"]}))
t.close()
```

## HTTP API

The full reference, with every endpoint's request and answer and how to use them together, is
[API.md](API.md). In short:

Start the server with `uv run robot-pick serve [--real [--auto]] [--backend yolo_world] [--port 8030]`. It
listens on 127.0.0.1 only and runs one tool at a time. With `--real`, every real move waits for `go` in
the terminal; `--real --auto` runs them without asking (use the page's **STOP**).

- `GET /` shows this help.
- `GET /tools` lists the tools with their JSON input schemas.
- `POST /tools/<name>` runs a tool; the body is its JSON arguments.
- `GET /objects` returns the object memory.
- `GET /frame.jpg` returns the last labelled camera frame of this run (404 before the first look).
- `POST /autolook` with `{"enabled": true, "interval_s": 1}` looks again and again from where the arm
  is; it never moves the arm. `interval_s` null (or left out) means as fast as it can: about one look
  every 4-6 s on the Intel Mac with YOLO-World, since stereo depth takes most of it. `{"enabled": false}`
  stops it. Tool calls, Reset and Rerun always go first. `GET /status` reports it under `autolook`
  (count, last duration, error).
- `POST /reset` forgets every object, observation and open plan, and clears the Rerun view. The arm
  does not move. It is not an agent tool.
- `POST /rerun` opens the Rerun 3D viewer on the computer running the server, or reuses an open one.
  It shows the table, the work-area sphere, the last and every later observation (point cloud,
  objects), each planned arm path as it is planned, and the arm twin following the real arm.
- `GET /model` says which models are configured and loaded: the detector (backend, weights, device),
  the stereo depth net, and the Claude model. `GET /model/progress` shows the loading (state, percent,
  stage, seconds left). `serve` starts loading at startup unless `--no-preload` is given;
  `POST /model/load` starts it on demand.
- `GET /motion/path` returns the current planned arm path, with its status, and the recent ones. Each
  is the tool point's polyline and the joint waypoints, in the BASE frame.
- `GET /robots` lists the robot profiles (`config.yaml robots:`, each with its own arm, cameras and
  calibration folder) and which is active; `POST /robot {"name": ...}` switches. The page has a robot
  picker in its header.
- `GET /work-area` returns the work-area sphere, which is set in the Station's
  `bin/station/station.yaml` (`work-area.radius-m`). The safety layer refuses moves that leave it.
- `POST /chat` with `{"message": "pick the red strawberry"}`: Claude (the agent below) runs the tools
  until it is done and returns `{reply, events}`. `GET /chat` returns the conversation with every tool
  step, while it runs too; `POST /chat/reset` starts a new one. Needs `ANTHROPIC_API_KEY` (or
  `ant auth login`) in the terminal that starts `serve`.
- `POST /stop` holds the arm where it is (torque stays on), stops the chat after the current step, and
  refuses every move, a failing pick's recovery lift included, until the next chat message or tool call.
- `GET /depth.jpg` returns the last depth map in colour (near red, far blue, no depth black).
- `GET /anaglyph.jpg` returns the last rectified pair overlaid: left in blue, right in red.

```
curl -X POST http://127.0.0.1:8030/tools/refresh_view -d '{"look_for": ["red ball"]}'
curl -X POST http://127.0.0.1:8030/tools/find_objects -d '{"query": "red ball"}'
curl -X POST http://127.0.0.1:8030/tools/plan_grasp -d '{"object_id": 3}'
curl -X POST http://127.0.0.1:8030/tools/execute -d '{"plan_id": "p1"}'
```

Every result has `ok`. A failed pick is still a normal answer: `ok` is true and `picked` is false. An
unknown tool returns 404.

## Station viewer page

The **Robot Pick** tab in the station viewer (`/robot-pick`) calls the same API:
- **Chat with Claude**: type what you want ("pick the red strawberry") and Claude runs the tools itself.
  Each step shows as it runs; open one for its full result. **STOP** in the header holds the arm and
  stops Claude. A red **AUTO** badge means moves run without asking (`serve --real --auto`).
- Header: whether motion is real or simulated, the detector, what the jaws hold, and when a call is
  waiting for `go` in the terminal.
- The last labelled frame from both cameras, with a **Look again** button (`refresh_view`).
- The depth map and the stereo overlay of the same look. In the overlay, sideways gaps between blue
  and red show distance (wider = nearer); vertical gaps mean the stereo calibration is off.
- The objects in memory. **Plan grasp** on a row runs `plan_grasp`; when a plan is ready, **Execute**
  runs it.
- A form for every tool that `GET /tools` lists, built from its input schema, so new tools appear
  without frontend changes. A list field takes comma-separated values.
- An action bar: **Look**, **Scan work area**, **Home**, **Open Rerun** (the Rerun viewer opens on the
  computer running `robot-pick serve`) and **Reset memory** (asks for confirmation first).
- **Auto-look** switch with an interval in seconds (blank = as fast as possible). While it runs, the
  pictures and the object list refresh after every look, and the other buttons keep working.
- With simulated motion, a banner says the physical arm does not move and how to restart with `--real`.
- When a real move waits for `go`, a banner shows that move (target, largest joint change, time,
  clearance) until you answer in the terminal.
- The call log, with each full JSON result.

`robot-pick serve` must be running; the API address can be changed in the header (default
`http://127.0.0.1:8030`). The API answers browser requests only from pages served by this machine
(localhost, 127.0.0.1, [::1]); other sites get 403, so a web page open in the browser cannot drive the
arm.

## Claude agent

Run `uv run robot-pick agent "grab the red ball" [--real] [--backend yolo_world]`. Leave out the
message to chat; `--chat` keeps chatting after the first message.

- **Credentials:** `ant auth login`, or set `ANTHROPIC_API_KEY`.
- **Model:** the `ANTHROPIC_MODEL` environment variable, default `claude-sonnet-5-5`.
- **Refusal fallback:** if the model declines, the API reruns the request on another model
  (`fallbacks: "default"`).
- **Behaviour** (the system prompt in `agent/agent.py`, from PLAN.md P6):
  - It calls `find_objects` first.
  - It looks again with `refresh_view` when the object is not present, is old or has low confidence.
  - If two objects match, it asks which one.
  - If the object is gone, it says so and does not move.
  - It explains infeasible plans, and tries once more after a failed pick.
