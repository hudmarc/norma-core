// A simulated robot-pick tools API for `npm run mock` (the real one: software/station/examples/robot-pick,
// `uv run robot-pick serve`, robot_pick/app/api.py). Dev-only; the app never imports this file.
//
// Same routes, tool specs and result shapes as the real API, with simulated motion and no cameras.
// The object memory starts with the objects of robot-pick's tests/test_tools.py `tools` fixture
// (ball, cube, cup), and reach/jaw limits come from its config.yaml, so the tools answer as there:
// the ball can be picked, the cube is too far, the cup is wider than the jaws.
//
// The chat (POST /chat) is answered by a scripted stand-in for Claude, not the model: it understands
// "pick the red ball", "find/where is ...", "what do you see", "put it down" and "go home", and runs the
// same tools the real agent would, one step at a time, so the page's live steps and STOP can be tried.
//
// GET /model, /model/progress, /motion/path, /work-area answer in the real shapes. The model load is
// simulated (a few seconds through the real stages, from construction or POST /model/load). The mock has
// no kinematics: a recorded path is the tool point in a straight line, and its joints_rad are null.

export interface MockResponse {
  status: number;
  contentType: string;
  body: string;
}

type Json = Record<string, unknown>;

/** One line of the chat, as robot_pick/app/api.py Chat reports it. */
export interface MockChatEvent {
  kind: 'user' | 'claude' | 'tool' | 'reply' | 'error';
  text?: string;
  name?: string;
  input?: Json;
  running?: boolean;
  ok?: boolean;
  result?: Json;
  at: number;
}

// Moves the real arm makes; refused after STOP until the next request (SafeArm.stopped).
const MOVING_TOOLS = new Set(['refresh_view', 'scan_workspace', 'execute', 'put_down', 'go_home']);
const STOPPED: Json = { ok: false, status: 'stopped', problems: ['the operator pressed Stop'] };
const MOCK_CLAUDE_HELP = '(mock Claude) I can pick things up, find them, tell you what is on the table, put down '
  + 'what I hold, or go home. Try "pick the red ball".';
type Status = 'present' | 'remembered' | 'gone';

interface MockObject {
  id: number;
  label: string;
  colour: string;
  x: number; // m, BASE frame: x forward, y left
  y: number;
  topZ: number;
  size: [number, number, number]; // length, width, height in m
  confidence: number;
  status: Status;
  lastSeen: number; // s since epoch
}

const REACH_M: [number, number] = [0.09, 0.155]; // config.yaml touch.reach_r_m
const MAX_OPEN_M = 0.05; // config.yaml grasp.max_open_mm
const STATUSES: Status[] = ['present', 'remembered', 'gone'];
const SCAN_ANGLES_DEG = [-40, -20, 0, 20, 40];
type Vec3 = [number, number, number];
const HOME: Vec3 = [0.16, 0.0, 0.06]; // config.yaml poses.home
const VIEW: Vec3 = [0.12, 0.0, 0.08]; // config.yaml poses.view
const WORK_AREA = { shape: 'sphere', radius_m: 0.4, center_m: [0, 0, 0], frame: 'BASE', units: 'm',
  source: 'mock (the real one: software/station/bin/station/station.yaml work-area)' };
const PATH_HISTORY = 20;
// config.yaml robots: two profiles, each with its own arm, cameras and calibration. In the mock the
// rebuilt 7.4 V arm is connected and its cameras are not calibrated yet, so the page's banner shows.
const MOCK_ROBOTS = [
  { name: 'elrobot-12v', description: 'the original follower, 12 V servos', arm_id: '5B8E113005', connected: false,
    arm_role: null, arm_role_source: null,
    calibration: { stereo: true, hand_eye: true, self_mask: true } },
  { name: 'elrobot-7v4', description: 'the leader arm rebuilt as a follower (7.4 V servos), USB2.0_CAM1 stereo cameras',
    arm_id: '5B61037142', connected: true, arm_role: 'follower', arm_role_source: 'station', calibration: { stereo: false, hand_eye: false, self_mask: false } },
];
const PATH_SAMPLES = 25;
// app/models.py STAGES, with the seconds one real load took (grounding_dino); the mock runs them 3x faster
const LOAD_STAGES: [string, string, number][] = [
  ['arm', 'arm API connection (camera pose)', 0.0], ['hand_eye', 'hand-eye calibration', 0.01],
  ['depth', 'stereo depth model', 1.22], ['detector', 'object detector', 10.17], ['cameras', 'stereo cameras', 5.74],
  ['memory', 'object memory', 0.0], ['self_mask', 'self mask', 0.01],
];

// tests/test_tools.py: _obs("ball", 0.12, 0.02), _obs("cube", 0.25, 0.0, colour="blue"),
// _obs("cup", 0.13, -0.04, colour="green", size=(0.09, 0.09, 0.08)); default size (0.04, 0.035, 0.03).
const FIXTURE_OBJECTS: Omit<MockObject, 'id' | 'status' | 'lastSeen'>[] = [
  { label: 'ball', colour: 'red', x: 0.12, y: 0.02, topZ: 0.03, size: [0.04, 0.035, 0.03], confidence: 0.8 },
  { label: 'cube', colour: 'blue', x: 0.25, y: 0.0, topZ: 0.03, size: [0.04, 0.035, 0.03], confidence: 0.8 },
  { label: 'cup', colour: 'green', x: 0.13, y: -0.04, topZ: 0.08, size: [0.09, 0.09, 0.08], confidence: 0.8 },
];

const schema = (properties: Json, required: string[]) => ({
  type: 'object',
  properties,
  required,
  additionalProperties: false,
});
const LOOK_FOR = { type: 'array', items: { type: 'string' }, description: 'extra object descriptions to detect; [] for none' };

// robot_pick/agent/tools.py TOOL_SPECS
export const TOOL_SPECS = [
  {
    name: 'describe_scene',
    description: 'Short summary of the objects the robot remembers (from its object memory; does not look again). Use it to answer what is on the table.',
    input_schema: schema({}, []),
  },
  {
    name: 'find_objects',
    description: "Search the object memory for things matching a description, e.g. 'red ball' or 'cube'; an empty query lists everything. Returns up to 5 objects, best first, each with id, label, measured colour, status (present = seen in the latest look; remembered = not seen lately, maybe hidden or out of view; gone = looked where it was and it was not there), age_s since it was last seen, confidence, a position hint in words, and whether the arm can reach it.",
    input_schema: schema({ query: { type: 'string', description: "what to look for; '' for all" } }, ['query']),
  },
  {
    name: 'refresh_view',
    description: "Look at the table again: move the arm to its viewing pose (real arm: the operator confirms the move) and run detection with both cameras, updating the object memory. Optional extra words to look for, e.g. ['red ball']: detection always looks for its standard list too. Returns what was seen, what is new, and what was expected but missing.",
    input_schema: schema({ look_for: LOOK_FOR }, ['look_for']),
  },
  {
    name: 'look',
    description: "Look with both cameras from wherever the arm is now: the arm does not move. Always gives the pictures, the depth map and the detections; object positions (and the object memory) are updated only when the arm's pose and the camera-on-gripper calibration are available. Optional extra words to look for, e.g. ['red ball'].",
    input_schema: schema({ look_for: LOOK_FOR }, ['look_for']),
  },
  {
    name: 'plan_grasp',
    description: "Plan a top-down grasp of one object from memory by its id. No motion. Returns a plan_id, whether it is feasible and why not, the jaw opening and the object's width across the jaws.",
    input_schema: schema({ object_id: { type: 'integer' } }, ['object_id']),
  },
  {
    name: 'execute',
    description: 'Carry out a grasp plan: move above the object, look again from close up, grasp it across its narrow side, lift, and check that the jaws hold something. The real arm asks the operator to confirm each move. Returns picked true/false and the reason.',
    input_schema: schema({ plan_id: { type: 'string' } }, ['plan_id']),
  },
  {
    name: 'put_down',
    description: 'Put the object currently held back down where it was picked up, open the jaws and lift.',
    input_schema: schema({}, []),
  },
  {
    name: 'scan_workspace',
    description: "Search the whole work area: move the arm through several viewpoints around its base (real arm: the operator confirms each move), look from each with both cameras, then return to the viewing pose. Use it when an object is not found from the normal view, or to take stock of the table. Slower than refresh_view. Optional extra words to look for, e.g. ['red ball'].",
    input_schema: schema({ look_for: LOOK_FOR }, ['look_for']),
  },
  {
    name: 'go_home',
    description: 'Move the arm to its home pose (gripper down, out over the table, clear of objects). Use it when a task is done or the operator asks the arm to go home.',
    input_schema: schema({}, []),
  },
];
const TOOL_NAMES = new Set(TOOL_SPECS.map((t) => t.name));

// How long each simulated call takes, so the page's busy and polling states show.
const TOOL_DELAY_MS: Record<string, number> = {
  refresh_view: 700,
  look: 400,
  scan_workspace: 2500,
  execute: 2000,
  put_down: 1200,
  go_home: 900,
};

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const round = (value: number, digits = 0) => Number(value.toFixed(digits));

export function positionHint(x: number, y: number, reach = REACH_M): string {
  const r = Math.hypot(x, y);
  const side = Math.abs(y) < 0.02
    ? 'straight ahead'
    : (Math.abs(y) < 0.05 ? 'a little ' : '') + (y > 0 ? 'left' : 'right');
  const [lo, hi] = reach;
  const where = lo <= r && r <= hi ? 'within reach' : r < lo ? 'too close to the base' : 'too far to reach';
  return `${(r * 100).toFixed(0)} cm out, ${side}, ${where}`;
}

function json(status: number, body: unknown): MockResponse {
  return { status, contentType: 'application/json', body: JSON.stringify(body, null, 1) };
}

export class MockRobotPick {
  private objects: MockObject[] = [];
  private nextObjectId = 1;
  private plans = new Map<string, { objectId: number; label: string }>();
  private nPlans = 0;
  private held: { label: string; objectId: number; x: number; y: number; z: number } | null = null;
  private nLooks = 0;
  private running: string | null = null;
  private autolook = {
    enabled: false,
    interval_s: null as number | null,
    look_for: [] as string[],
    count: 0,
    last_ms: null as number | null,
    last_at: null as number | null,
    error: null as string | null,
  };
  private autolookTimer: ReturnType<typeof setTimeout> | null = null;
  private chatEvents: MockChatEvent[] = [];
  private chatRunning = false;
  private chatCancelled = false;
  private stopped = false;
  private readonly delayScale: number;
  private loadStartedAt = 0; // ms
  private tool: Vec3 = [...VIEW];
  private paths: Json[] = [];
  private robot = 'elrobot-7v4';
  private nPaths = 0;

  /** delayScale: 0 makes every simulated call instant (tests). */
  constructor({ delayScale = 1 }: { delayScale?: number } = {}) {
    this.delayScale = delayScale;
    this.loadStartedAt = Date.now();
    this.look(); // start with one look, so the page has pictures to show
  }

  private async delay(name: string): Promise<void> {
    await sleep((TOOL_DELAY_MS[name] ?? 150) * this.delayScale);
  }

  stop(): void {
    if (this.autolookTimer) clearTimeout(this.autolookTimer);
    this.autolookTimer = null;
  }

  async handle(method: string, rawPath: string, body: string): Promise<MockResponse> {
    const path = rawPath.split('?', 1)[0];
    if (method === 'GET') {
      switch (path) {
        case '/status':
          return json(200, {
            ok: true,
            real: false,
            backend: 'mock',
            holding: this.held?.label ?? null,
            busy: this.running !== null,
            running: this.running,
            frame: this.nLooks ? `mock/observe_${this.nLooks}.jpg` : null,
            n_looks: this.nLooks,
            awaiting_go: null,
            autolook: this.autolook,
            auto: false,
            chat_running: this.chatRunning,
            stopped: this.stopped,
            models: this.loadProgress().state,
            robot: this.robot,
            arm_id: MOCK_ROBOTS.find((r) => r.name === this.robot)?.arm_id,
          });
        case '/chat':
          return json(200, { ok: true, running: this.chatRunning, events: [...this.chatEvents] });
        case '/model/progress':
          return json(200, { ok: true, ...this.loadProgress() });
        case '/model': {
          const p = this.loadProgress();
          const loaded = p.state === 'ready';
          return json(200, {
            ok: true, state: p.state, percent: p.percent,
            detector: { backend: 'mock', loaded, model: null, device: loaded ? 'cpu' : null, weights_on_disk: null },
            depth: { model: 'crestereo', size: '240x320', loaded, file: loaded ? 'mock' : null, providers: loaded ? ['CPUExecutionProvider'] : null },
            agent: { model: 'mock Claude (scripted)', started: this.chatEvents.length > 0,
              note: "Claude runs on Anthropic's API; it starts with the first chat message" },
          });
        }
        case '/motion/path':
          return json(200, { ok: true, frame: 'BASE', units: 'm', real: false,
            current: this.paths.at(-1) ?? null, recent: this.paths.slice(0, -1), work_area: WORK_AREA });
        case '/robots':
          return json(200, {
            ok: true, active: this.robot, setting: 'auto', arm_api_answering: true,
            robots: MOCK_ROBOTS.map((r) => ({
              ...r, active: r.name === this.robot, arm_calibrated: r.connected ? true : null,
              uncalibrated_motors: r.connected ? [] : null, calib_dir: `mock/calib/${r.name}`,
            })),
          });
        case '/work-area':
          return json(200, { ok: true, work_area: WORK_AREA });
        case '/':
          return { status: 200, contentType: 'text/plain; charset=utf-8', body: 'Mock robot-pick API (npm run mock).\n' };
        case '/tools':
          return json(200, TOOL_SPECS);
        case '/objects':
          return json(200, this.findObjects(''));
        case '/frame.jpg':
        case '/depth.jpg':
        case '/anaglyph.jpg':
          if (!this.nLooks) return json(404, { ok: false, error: 'no picture yet: POST /tools/refresh_view' });
          return { status: 200, contentType: 'image/svg+xml', body: this.picture(path) };
        default:
          return json(404, { ok: false, error: `no ${path}; see GET /` });
      }
    }
    if (method !== 'POST') return json(405, { ok: false, error: `${method} not supported` });

    let args: unknown;
    try {
      args = JSON.parse(body || '{}');
    } catch (e) {
      return json(400, { ok: false, error: `bad JSON body: ${String(e)}` });
    }
    if (typeof args !== 'object' || args === null || Array.isArray(args)) {
      return json(400, { ok: false, error: 'bad JSON body: the body must be a JSON object' });
    }
    const a = args as Json;

    if (path === '/autolook') return this.setAutolook(a);
    if (path === '/robot') {
      const name = typeof a.name === 'string' ? a.name : '';
      if (!name) return json(400, { ok: false, error: 'send {"name": "<robot>"}; GET /robots lists them' });
      if (this.chatRunning) return json(409, { ok: false, error: 'Claude is still working: Stop it first' });
      if (this.held) return json(409, { ok: false, error: `holding the ${this.held.label}: put it down before switching robots` });
      const r = MOCK_ROBOTS.find((x) => x.name === name);
      if (!r) return json(409, { ok: false, error: `no robot '${name}' in config.yaml robots: ${MOCK_ROBOTS.map((x) => x.name).join(', ')}` });
      this.robot = name;
      this.plans.clear();
      this.chatEvents = [];
      this.loadStartedAt = Date.now();
      return json(200, { ok: true, robot: name, arm_id: r.arm_id, calib_dir: `mock/calib/${name}`, loading: true });
    }
    if (path === '/model/load') return json(200, { ok: true, ...this.loadProgress() }); // loading since start
    if (path === '/stop') {
      this.stopped = true;
      this.chatCancelled = true;
      return json(200, { ok: true, held: { held: true, simulated: true } });
    }
    if (path === '/chat/reset') {
      if (this.chatRunning) return json(200, { ok: false, error: 'Claude is still working on the last message: Stop it first' });
      this.chatEvents = [];
      return json(200, { ok: true });
    }
    if (path === '/chat') {
      const message = typeof a.message === 'string' ? a.message.trim() : '';
      if (!message) return json(400, { ok: false, error: 'send {"message": "pick the red strawberry"}' });
      if (this.chatRunning) return json(409, { ok: false, error: 'Claude is still working on the last message' });
      return json(200, await this.chat(message));
    }
    if (path === '/rerun') {
      return json(200, { ok: true, viewer: 'opened', observation_logged: this.nLooks > 0, arm_twin: true, note: 'mock: no Rerun viewer was started' });
    }
    if (path === '/reset') {
      this.objects = [];
      this.plans.clear();
      return json(200, { ok: true, objects: 0, rerun_cleared: false, note: 'the arm and what the jaws hold are unchanged' });
    }
    if (!path.startsWith('/tools/')) return json(404, { ok: false, error: `no ${path}; see GET /` });

    const name = path.slice('/tools/'.length);
    this.running = name;
    this.stopped = false; // a new operator request ends a Stop
    try {
      await this.delay(name);
      return json(TOOL_NAMES.has(name) ? 200 : 404, this.call(name, a));
    } finally {
      this.running = null;
    }
  }

  private call(name: string, args: Json): Json {
    if (this.stopped && MOVING_TOOLS.has(name)) return { ...STOPPED };
    const spec = TOOL_SPECS.find((t) => t.name === name);
    if (!spec) return { ok: false, error: `unknown tool '${name}'; tools: ${JSON.stringify([...TOOL_NAMES].sort())}` };
    const props = Object.keys(spec.input_schema.properties);
    const missing = spec.input_schema.required.filter((k) => !(k in args));
    const extra = Object.keys(args).filter((k) => !props.includes(k));
    if (missing.length || extra.length) {
      return { ok: false, error: `${name}: missing ${JSON.stringify(missing)}, unexpected ${JSON.stringify(extra)}` };
    }
    switch (name) {
      case 'describe_scene': return this.describeScene();
      case 'find_objects': return this.findObjects(String(args.query ?? ''));
      case 'refresh_view': return this.refreshView();
      case 'look': return this.refreshView();
      case 'plan_grasp': return this.planGrasp(Number(args.object_id));
      case 'execute': return this.execute(String(args.plan_id ?? ''));
      case 'put_down': return this.putDown();
      case 'scan_workspace': return this.scanWorkspace();
      case 'go_home':
        this.moveTool('home', HOME);
        return { ok: true, simulated: true };
      default: return { ok: false, error: `unknown tool '${name}'` };
    }
  }

  // -- chat (scripted stand-in for Claude) ----------------------------------------------------------

  private addEvent(ev: Omit<MockChatEvent, 'at'>): void {
    const e: MockChatEvent = { ...ev, at: Date.now() / 1000 };
    const last = this.chatEvents[this.chatEvents.length - 1];
    if (e.kind === 'tool' && !e.running && last?.running) this.chatEvents[this.chatEvents.length - 1] = e;
    else this.chatEvents.push(e);
  }

  /** Runs one tool as a chat step: shown as running, then replaced by its result. null = stopped. */
  private async step(name: string, input: Json): Promise<Json | null> {
    if (this.chatCancelled) return null;
    this.addEvent({ kind: 'tool', name, input, running: true });
    await this.delay(name);
    const result = this.call(name, input);
    this.addEvent({ kind: 'tool', name, input, running: false, ok: Boolean(result.ok), result });
    return this.chatCancelled ? null : result;
  }

  private async chat(message: string): Promise<Json> {
    this.chatRunning = true;
    this.chatCancelled = false;
    this.stopped = false;
    this.running = 'chat';
    this.addEvent({ kind: 'user', text: message });
    try {
      const reply = (await this.script(message)) ?? 'Stopped: the arm is held where it is.';
      this.addEvent({ kind: 'reply', text: reply });
      return { ok: true, reply, running: false, events: [...this.chatEvents] };
    } finally {
      this.chatRunning = false;
      this.running = null;
    }
  }

  /** What the mock "Claude" does with a message; null when STOP ended it. */
  private async script(message: string): Promise<string | null> {
    const m = message.toLowerCase().replace(/[^a-z0-9 ]/g, ' ');
    const words = m.split(/\s+/).filter(Boolean);
    const has = (...ws: string[]) => ws.some((w) => words.includes(w));
    const object = words
      .filter((w) => !['pick', 'up', 'grab', 'take', 'get', 'find', 'where', 'is', 'the', 'a', 'an', 'please', 'me', 'can', 'you'].includes(w))
      .join(' ');

    if (has('home')) {
      const r = await this.step('go_home', {});
      return r && (r.ok ? 'The arm is home.' : `Could not go home: ${String(r.status ?? r.error)}.`);
    }
    if (has('put', 'drop', 'release')) {
      const r = await this.step('put_down', {});
      return r && (r.ok ? `Put the ${String(r.put_down)} back down.` : `${String(r.error ?? r.status)}.`);
    }
    if (has('see', 'describe', 'table', 'what')) {
      const r = await this.step('describe_scene', {});
      return r && String(r.text);
    }
    if (has('pick', 'grab', 'take', 'get', 'find', 'where') && object) {
      this.addEvent({ kind: 'claude', text: `Looking for the ${object}.` });
      let r = await this.step('find_objects', { query: object });
      if (!r) return null;
      let found = (r.objects as Json[]).filter((o) => o.status === 'present');
      if (!found.length) {
        r = await this.step('refresh_view', { look_for: [object] });
        if (!r) return null;
        r = await this.step('find_objects', { query: object });
        if (!r) return null;
        found = (r.objects as Json[]).filter((o) => o.status === 'present');
      }
      if (!found.length) return `I can't see a ${object} on the table.`;
      const o = found[0];
      if (has('find', 'where') && !has('pick', 'grab', 'take', 'get')) return `The ${object} is #${String(o.id)}, ${String(o.position_hint)}.`;
      const plan = await this.step('plan_grasp', { object_id: o.id });
      if (!plan) return null;
      if (!plan.feasible) return `I can't pick the ${object}: ${String(plan.reason || plan.error)}.`;
      const ex = await this.step('execute', { plan_id: plan.plan_id });
      if (!ex) return null;
      return ex.ok && ex.picked ? `Picked up the ${object}.` : `The pick failed: ${String(ex.error ?? ex.reason ?? ex.status)}.`;
    }
    return MOCK_CLAUDE_HELP;
  }

  // -- tools -------------------------------------------------------------------------------------

  private describeScene(): Json {
    const objs = this.sorted(this.objects.filter((o) => o.status !== 'gone')).slice(0, 10);
    if (!objs.length) {
      return { ok: true, text: "I don't remember any objects yet; refresh_view looks at the table.", objects: [] };
    }
    const text = objs
      .map((o) => `#${o.id} ${o.label.includes(o.colour) ? '' : `${o.colour} `}${o.label} (${o.status}, ${positionHint(o.x, o.y)})`)
      .join('; ');
    return { ok: true, text, objects: objs.map((o) => this.entry(o)), holding: this.held?.label ?? null };
  }

  private findObjects(query: string): Json {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    const found = words.length
      ? this.objects.filter((o) => words.some((w) => o.label.includes(w) || o.colour === w))
      : this.objects;
    return { ok: true, query, objects: this.sorted(found).slice(0, 5).map((o) => this.entry(o)) };
  }

  private refreshView(): Json {
    const before = new Set(this.objects.map((o) => o.id));
    const seen = this.look();
    return {
      ok: true,
      moved_to_view: false,
      positions: true,
      no_positions_because: null,
      seen: seen.map((o) => this.entry(o)),
      new_ids: seen.filter((o) => !before.has(o.id)).map((o) => o.id),
      missing: [],
      frame: `mock/observe_${this.nLooks}.jpg`,
    };
  }

  private planGrasp(objectId: number): Json {
    const o = this.objects.find((x) => x.id === objectId);
    if (!o) return { ok: false, error: `no object #${objectId}` };
    if (o.status === 'gone') return { ok: false, error: `#${objectId} is gone (looked where it was, not there): refresh_view` };
    const across = Math.min(o.size[0], o.size[1]);
    const r = Math.hypot(o.x, o.y);
    let feasible = true;
    let reason = '';
    if (across > MAX_OPEN_M) {
      feasible = false;
      reason = `${(across * 100).toFixed(1)} cm across is wider than the jaws open (${(MAX_OPEN_M * 100).toFixed(0)} cm)`;
    }
    if (r < REACH_M[0] || r > REACH_M[1]) {
      feasible = false;
      reason = `${positionHint(o.x, o.y)} (reach ${(REACH_M[0] * 100).toFixed(0)}-${(REACH_M[1] * 100).toFixed(0)} cm)`;
    }
    this.nPlans += 1;
    const planId = `p${this.nPlans}`;
    if (feasible) this.plans.set(planId, { objectId, label: o.label });
    return {
      ok: true,
      plan_id: feasible ? planId : null,
      feasible,
      reason,
      object: `#${objectId} ${o.label}`,
      status: o.status,
      jaw_turn_deg: 0,
      open_fraction: round(Math.min(1, (across + 0.015) / MAX_OPEN_M), 2),
      width_across_jaws_cm: round(across * 100, 1),
      note: 'the plan is redone from a close look above the object when it is executed',
    };
  }

  private execute(planId: string): Json {
    const plan = this.plans.get(planId);
    this.plans.delete(planId);
    if (!plan) return { ok: false, error: `no plan '${planId}' (plans are used once): call plan_grasp` };
    if (this.held) return { ok: false, error: `already holding the ${this.held.label}: put_down first` };
    const o = this.objects.find((x) => x.id === plan.objectId);
    if (o) {
      this.moveTool('above it, to look again', [o.x, o.y, VIEW[2]]);
      this.moveTool('pre-grasp, above it', [o.x, o.y, Math.max(o.topZ + 0.02, 0.045)]);
      this.moveTool('down to grasp height', [o.x, o.y, Math.max(o.topZ - 0.015, 0.012)]);
      this.moveTool('lift', [o.x, o.y, VIEW[2]]);
    }
    this.held = { label: plan.label, objectId: plan.objectId, x: o?.x ?? VIEW[0], y: o?.y ?? VIEW[1], z: o ? Math.max(o.topZ - 0.015, 0.012) : 0.02 };
    return {
      ok: true,
      picked: true,
      simulated: true,
      reason: null,
      stopped_at: null,
      close_look_moved_estimate_cm: 0.4,
      jaws_closed_mm: 31,
      jaws_after_lift_mm: 31,
    };
  }

  private putDown(): Json {
    if (!this.held) return { ok: false, error: 'not holding anything I picked' };
    const { label, x, y, z } = this.held;
    this.moveTool('above where it was', [x, y, VIEW[2]]);
    this.moveTool('lower it', [x, y, z + 0.005]);
    this.moveTool('lift away', [x, y, VIEW[2]]);
    this.held = null;
    return { ok: true, put_down: label };
  }

  private scanWorkspace(): Json {
    const before = new Set(this.objects.map((o) => o.id));
    const views: Json[] = [];
    let seen: MockObject[] = [];
    for (const deg of SCAN_ANGLES_DEG) {
      const name = `${deg >= 0 ? '+' : ''}${deg} deg`;
      const a = (deg * Math.PI) / 180;
      this.moveTool(`scan view ${name}`, [VIEW[0] * Math.cos(a), VIEW[0] * Math.sin(a), VIEW[2]]);
      if (views.length) {
        views.push({ view: name, looked: false, reason: 'simulated move (cameras did not move)' });
        continue;
      }
      seen = this.look();
      views.push({ view: name, looked: true, objects: seen.map((o) => o.id), frame: `mock/observe_${this.nLooks}.jpg` });
    }
    this.moveTool('view', VIEW);
    return {
      ok: true,
      simulated: true,
      views,
      back_at_view_pose: true,
      seen: seen.map((o) => this.entry(o)),
      new_ids: seen.filter((o) => !before.has(o.id)).map((o) => o.id),
    };
  }

  // -- simulation ----------------------------------------------------------------------------------

  /** app/models.py LoadProgress.snapshot(), for a load that started at construction. */
  private loadProgress(): Json {
    const scale = this.delayScale / 3;
    const elapsed = (Date.now() - this.loadStartedAt) / 1000;
    const total = LOAD_STAGES.reduce((t, [, , sec]) => t + sec, 0) * scale;
    let t0 = 0;
    let running: Json | null = null;
    const stages = LOAD_STAGES.map(([name, label, sec]) => {
      const dur = sec * scale;
      const start = t0;
      t0 += dur;
      const state = elapsed >= start + dur ? 'done' : elapsed >= start ? 'running' : 'pending';
      const st: Json = { name, label, state, seconds: state === 'done' ? round(dur, 2) : null,
        expected_s: round(dur, 1), measured: true };
      if (state === 'running') {
        st.elapsed_s = round(elapsed - start, 1);
        running = st;
      }
      return st;
    });
    const ready = elapsed >= total;
    const cur = running as Json | null;
    return {
      state: ready ? 'ready' : 'loading', progress: ready ? 1 : round(Math.min(elapsed / total, 0.99), 3),
      percent: ready ? 100 : Math.round(Math.min(elapsed / total, 0.99) * 100), backend: 'mock',
      stage: cur ? cur.name : null, stage_label: cur ? cur.label : null,
      elapsed_s: round(Math.min(elapsed, total), 1), remaining_s: ready ? null : round(total - elapsed, 1),
      estimate_from: 'last load', stages, notes: {}, error: null,
    };
  }

  /** A simulated move of the tool point, recorded like SafeArm records a checked path (no joints). */
  private moveTool(label: string, to: Vec3): void {
    const from = this.tool;
    const pts = Array.from({ length: PATH_SAMPLES }, (_, i) => {
      const s = i / (PATH_SAMPLES - 1);
      return [0, 1, 2].map((k) => round(from[k] + s * (to[k] - from[k]), 5)) as Vec3;
    });
    const now = Date.now() / 1000;
    this.nPaths += 1;
    this.paths.push({
      id: this.nPaths, label, status: 'reached', ok: true, real: false, created_at: now, updated_at: now, problems: [],
      target: { position_m: to, matrix: null }, gripper: null,
      start: { joints_rad: null, tcp_m: pts[0] }, goal: { joints_rad: null, tcp_m: pts[PATH_SAMPLES - 1] },
      waypoints: pts.map((p, i) => ({ s: round(i / (PATH_SAMPLES - 1), 4), joints_rad: null, tcp_m: p })),
      tcp_path_m: pts, duration_s: 0, max_joint_delta_deg: null, min_clearance_m: null,
      max_work_area_m: round(Math.max(...pts.map((p) => Math.hypot(...p))), 4),
      motion: { status: 'reached', duration_ms: 0, simulated: true },
    });
    if (this.paths.length > PATH_HISTORY) this.paths.shift();
    this.tool = [...to];
  }

  /** One observation: every fixture object on the table is seen (re-added after /reset). */
  private look(): MockObject[] {
    const now = Date.now() / 1000;
    this.nLooks += 1;
    const seen = FIXTURE_OBJECTS
      .filter((f) => this.held?.label !== f.label)
      .map((f) => {
        let o = this.objects.find((x) => x.label === f.label);
        if (!o) {
          o = { ...f, size: [...f.size], id: this.nextObjectId++, status: 'present', lastSeen: now };
          this.objects.push(o);
        }
        o.status = 'present';
        o.lastSeen = now;
        o.confidence = round(0.75 + Math.random() * 0.2, 2);
        return o;
      });
    for (const o of this.objects) {
      if (!seen.includes(o) && o.status === 'present') o.status = 'remembered';
    }
    return seen;
  }

  private setAutolook(body: Json): MockResponse {
    if (!('enabled' in body)) {
      return json(400, { ok: false, error: 'send {"enabled": true|false, "interval_s": seconds|null}' });
    }
    const interval = body.interval_s;
    if (interval != null && (typeof interval !== 'number' || interval < 0 || interval > 3600)) {
      return json(400, { ok: false, error: 'interval_s: seconds between looks, 0-3600, or null for as fast as possible' });
    }
    this.autolook.enabled = Boolean(body.enabled);
    this.autolook.interval_s = typeof interval === 'number' && interval > 0 ? interval : null;
    this.autolook.look_for = Array.isArray(body.look_for) ? body.look_for.map(String) : [];
    this.autolook.error = null;
    this.stop();
    if (this.autolook.enabled) this.scheduleAutolook();
    return json(200, { ok: true, ...this.autolook });
  }

  private scheduleAutolook(): void {
    const lookMs = 400; // a simulated look "as fast as it can"
    const waitMs = Math.max(lookMs, (this.autolook.interval_s ?? 0) * 1000);
    this.autolookTimer = setTimeout(() => {
      if (!this.autolook.enabled) return;
      if (this.running === null) {
        this.look();
        this.autolook.count += 1;
        this.autolook.last_ms = lookMs;
        this.autolook.last_at = Date.now() / 1000;
      }
      this.scheduleAutolook();
    }, waitMs);
  }

  private sorted(objs: MockObject[]): MockObject[] {
    return [...objs].sort((a, b) => STATUSES.indexOf(a.status) - STATUSES.indexOf(b.status) || b.lastSeen - a.lastSeen);
  }

  private entry(o: MockObject): Json {
    const r = Math.hypot(o.x, o.y);
    return {
      id: o.id,
      label: o.label,
      colour: o.colour,
      status: o.status,
      age_s: Math.round(Date.now() / 1000 - o.lastSeen),
      confidence: round(o.confidence, 2),
      position_hint: positionHint(o.x, o.y),
      reachable: REACH_M[0] <= r && r <= REACH_M[1],
      size_cm: o.size.map((v) => round(v * 100, 1)),
      position_cm: [round(o.x * 100, 1), round(o.y * 100, 1), round(o.topZ * 100, 1)],
    };
  }

  /** Stand-ins for the camera pictures: the table seen from above, objects where memory has them. */
  private picture(path: string): string {
    const W = 640;
    const H = 360;
    // BASE frame -> picture: x forward goes up, y left goes left; 1 m = 1600 px.
    const px = (o: MockObject) => ({ cx: W / 2 - o.y * 1600, cy: H - 20 - o.x * 1600 });
    const visible = this.objects.filter((o) => o.status !== 'gone' && this.held?.objectId !== o.id);
    const caption = `mock look #${this.nLooks}`;
    const text = (x: number, y: number, s: string, fill = '#fff') =>
      `<text x="${x}" y="${y}" fill="${fill}" font-family="monospace" font-size="14">${s}</text>`;

    let body: string;
    if (path === '/depth.jpg') {
      body = `<defs><linearGradient id="d" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#c0392b"/><stop offset="1" stop-color="#2c3e9e"/></linearGradient></defs>`
        + `<rect width="${W}" height="${H}" fill="url(#d)"/>`
        + visible.map((o) => {
          const { cx, cy } = px(o);
          return `<circle cx="${cx}" cy="${cy}" r="${o.size[0] * 800}" fill="#ff3b1f"/>`;
        }).join('');
    } else if (path === '/anaglyph.jpg') {
      body = `<rect width="${W}" height="${H}" fill="#222"/>`
        + visible.map((o) => {
          const { cx, cy } = px(o);
          const r = o.size[0] * 800;
          return `<circle cx="${cx - 6}" cy="${cy}" r="${r}" fill="none" stroke="#3b6cff" stroke-width="3"/>`
            + `<circle cx="${cx + 6}" cy="${cy}" r="${r}" fill="none" stroke="#ff3b3b" stroke-width="3"/>`;
        }).join('');
    } else {
      const colours: Record<string, string> = { red: '#d9342b', blue: '#2b6cd9', green: '#2bb24c' };
      body = `<rect width="${W}" height="${H}" fill="#6b5a45"/>`
        + `<circle cx="${W / 2}" cy="${H - 20}" r="${REACH_M[1] * 1600}" fill="none" stroke="#ffffff55" stroke-dasharray="6 6"/>`
        + `<circle cx="${W / 2}" cy="${H - 20}" r="${REACH_M[0] * 1600}" fill="none" stroke="#ffffff55" stroke-dasharray="6 6"/>`
        + visible.map((o) => {
          const { cx, cy } = px(o);
          const w = o.size[1] * 1600;
          const h = o.size[0] * 1600;
          return `<rect x="${cx - w / 2}" y="${cy - h / 2}" width="${w}" height="${h}" rx="${o.label === 'cube' ? 2 : w / 2}" fill="${colours[o.colour] ?? '#999'}"/>`
            + `<rect x="${cx - w / 2 - 4}" y="${cy - h / 2 - 4}" width="${w + 8}" height="${h + 8}" fill="none" stroke="#0f0" stroke-width="2"/>`
            + text(cx - w / 2 - 4, cy - h / 2 - 10, `#${o.id} ${o.label} ${o.confidence.toFixed(2)}`, '#0f0');
        }).join('');
    }
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${body}${text(10, 22, caption)}</svg>`;
  }
}
