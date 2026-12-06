import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Box, Check, ChevronRight, Eye, Hand, House, Images, Loader2, MessageSquare, OctagonX, Play, Radar, RefreshCw, Search, Send, Terminal, Trash2, X } from 'lucide-react';

// Talks to the robot-pick tools API (software/station/examples/robot-pick: `uv run robot-pick serve`).
// The tool forms are built from GET /tools, so every tool the API offers can be called from here.

const DEFAULT_API = 'http://127.0.0.1:8030';
const API_KEY = 'robotPick.apiUrl';
const LIVE_PICTURES_KEY = 'robotPick.livePictures';

interface JsonSchemaProp {
  type: 'string' | 'integer' | 'array';
  description?: string;
  items?: { type: string };
}
interface ToolSpec {
  name: string;
  description: string;
  input_schema: { properties: Record<string, JsonSchemaProp>; required: string[] };
}
type ToolResult = Record<string, unknown> & { ok?: boolean; error?: string };
interface RobotObject {
  id: number;
  label: string;
  colour: string | null;
  status: 'present' | 'remembered' | 'gone';
  age_s: number;
  confidence: number;
  position_hint: string;
  reachable: boolean;
  size_cm: number[];
  position_cm: number[];
}
interface Status {
  ok: boolean;
  real: boolean;
  backend: string;
  holding: string | null;
  busy: boolean;
  frame: string | null;
  awaiting_go: { move: string | null; prompt: string; since: number } | null;
  n_looks: number;
  autolook: AutoLookState;
  auto?: boolean;
  chat_running?: boolean;
  stopped?: boolean;
  robot?: string | null;
  arm_id?: string;
}
/** GET /robots: the robot profiles of config.yaml (each with its own arm, cameras and calibration). */
interface RobotProfile {
  name: string;
  description: string;
  arm_id: string;
  active: boolean;
  connected: boolean;
  /** leader / follower: set per arm on the Station page (arm_role_source "station"), else from the supply voltage */
  arm_role?: 'leader' | 'follower' | null;
  arm_role_source?: 'station' | 'voltage' | null;
  arm_calibrated: boolean | null;
  uncalibrated_motors: number[] | null;
  calib_dir: string;
  calibration: { stereo: boolean; hand_eye: boolean; self_mask: boolean };
}
interface RobotsInfo {
  ok: boolean;
  active: string | null;
  arm_api_answering: boolean;
  robots: RobotProfile[];
}

/** What the active robot still needs before looks and picks work, as lines for the banner. */
export function robotProblems(r: RobotProfile, armApiAnswering: boolean): string[] {
  const out: string[] = [];
  const flag = ` --robot ${r.name}`;
  if (!armApiAnswering) out.push('The arm API (port 8020) is not answering.');
  else if (!r.connected) out.push(`Its arm ${r.arm_id} is not on the station: plug in its USB cable and power.`);
  else if (r.arm_role === 'leader') {
    out.push(`Its arm ${r.arm_id} is set as a leader${r.arm_role_source === 'voltage' ? ' (guessed from its supply voltage)' : ''}: on the Station page, set its Role to Follower.`);
  } else if (r.arm_calibrated === false) {
    const motors = r.uncalibrated_motors?.length ? `motor ${r.uncalibrated_motors.join(', ')}` : 'some motors';
    out.push(`Its arm is not calibrated (${motors}): in the station UI, calibrate the bus again and check every motor goes 0-100 %, then Save.`);
  }
  if (!r.calibration.stereo) out.push(`No stereo camera calibration: uv run robot-pick calib-capture --fresh${flag}, then calib-solve${flag}.`);
  if (!r.calibration.hand_eye) out.push(`No camera-on-gripper calibration: uv run robot-pick hand-eye-capture --real --fresh${flag}, then hand-eye-solve${flag}.`);
  if (!r.calibration.self_mask) out.push(`No gripper self mask: over a clear table, uv run robot-pick self-mask${flag}.`);
  return out;
}
interface ChatEvent {
  kind: 'user' | 'claude' | 'tool' | 'reply' | 'error';
  text?: string;
  name?: string;
  input?: Record<string, unknown>;
  running?: boolean;
  ok?: boolean;
  result?: ToolResult;
  at: number;
}
interface AutoLookState {
  enabled: boolean;
  interval_s: number | null;
  count: number;
  last_ms: number | null;
  last_at: number | null;
  error: string | null;
}
interface LogEntry {
  id: number;
  tool: string;
  args: Record<string, unknown>;
  result: ToolResult;
  ms: number;
  at: string;
}

// Readable names for the tools Claude runs; an unknown tool shows its own name.
const TOOL_LABELS: Record<string, string> = {
  describe_scene: 'Recall the scene',
  find_objects: 'Find objects',
  refresh_view: 'Look',
  look: 'Look from here',
  plan_grasp: 'Plan a grasp',
  execute: 'Pick',
  put_down: 'Put down',
  scan_workspace: 'Scan the work area',
  go_home: 'Go home',
};
const toolLabel = (name?: string) => (name ? (TOOL_LABELS[name] ?? name) : 'tool');

// Example prompts: a click fills the box but does not send, since a message can move the arm.
const CHAT_SUGGESTIONS = ['what do you see?', 'pick the red strawberry', 'go home'];

function formatToolArgs(input?: Record<string, unknown>): string {
  return Object.entries(input ?? {})
    .filter(([, v]) => !(Array.isArray(v) && v.length === 0) && v !== '')
    .map(([k, v]) => `${k} ${Array.isArray(v) ? v.join(', ') : JSON.stringify(v)}`)
    .join(' · ');
}

const clock = (at: number) => new Date(at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

function ChatBubble({ who, at, tone, children }: { who: string; at: number; tone: 'user' | 'claude' | 'error'; children: ReactNode }) {
  const mine = tone === 'user';
  const style = {
    user: 'bg-accent-info-bg text-text-primary',
    claude: 'bg-surface-secondary text-text-primary',
    error: 'border border-accent-danger bg-accent-critical-bg text-accent-danger',
  }[tone];
  return (
    <div className={`flex max-w-[85%] flex-col gap-0.5 ${mine ? 'ml-auto items-end' : 'items-start'}`}>
      <div className="px-1 text-[10px] text-text-muted">
        {who} · {clock(at)}
      </div>
      <div className={`whitespace-pre-wrap break-words rounded-lg px-3 py-2 font-sans text-sm leading-snug ${style}`}>{children}</div>
    </div>
  );
}

// One step of a chat: what you or Claude said, or a tool Claude ran (open it for the full result).
function ChatLine({ ev }: { ev: ChatEvent }) {
  if (ev.kind === 'user') return <ChatBubble who="You" at={ev.at} tone="user">{ev.text}</ChatBubble>;
  if (ev.kind === 'reply') return <ChatBubble who="Claude" at={ev.at} tone="claude">{ev.text}</ChatBubble>;
  if (ev.kind === 'error') return <ChatBubble who="Error" at={ev.at} tone="error">{ev.text}</ChatBubble>;
  if (ev.kind === 'claude')
    return <div className="ml-1 whitespace-pre-wrap border-l-2 border-border-default pl-2 text-xs italic text-text-secondary">{ev.text}</div>;

  const why = !ev.running && !ev.ok ? (ev.result?.error ?? ev.result?.reason ?? ev.result?.status) : null;
  const args = formatToolArgs(ev.input);
  const icon = ev.running ? (
    <Loader2 size={12} className="shrink-0 animate-spin text-accent-warning" aria-label="running" />
  ) : ev.ok ? (
    <Check size={12} className="shrink-0 text-accent-success" aria-label="done" />
  ) : (
    <X size={12} className="shrink-0 text-accent-danger" aria-label="failed" />
  );
  return (
    <details className="ml-1 rounded border border-border-subtle bg-surface-primary px-2 py-1 text-xs">
      <summary className="flex cursor-pointer list-none flex-wrap items-center gap-x-1.5 text-text-secondary [&::-webkit-details-marker]:hidden">
        {icon}
        <span className="font-semibold text-text-primary">{toolLabel(ev.name)}</span>
        {args && <span className="min-w-0 truncate text-text-muted">{args}</span>}
        {ev.running && <span className="text-accent-warning">running…</span>}
        {ev.result && <span className="ml-auto shrink-0 text-[10px] text-text-muted">details</span>}
        {why != null && <span className="basis-full pl-[18px] text-accent-danger">{String(why)}</span>}
      </summary>
      {ev.result && (
        <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap text-[11px] text-text-muted">
          {JSON.stringify(ev.result, null, 1)}
        </pre>
      )}
    </details>
  );
}

const STATUS_STYLE: Record<RobotObject['status'], string> = {
  present: 'bg-accent-success-bg text-accent-success',
  remembered: 'bg-accent-warning/15 text-accent-warning',
  gone: 'bg-surface-tertiary text-text-muted',
};

function argsFromForm(spec: ToolSpec, form: Record<string, string>): Record<string, unknown> {
  const args: Record<string, unknown> = {};
  for (const [key, prop] of Object.entries(spec.input_schema.properties)) {
    const raw = (form[key] ?? '').trim();
    if (prop.type === 'integer') args[key] = raw === '' ? NaN : Number.parseInt(raw, 10);
    else if (prop.type === 'array') args[key] = raw === '' ? [] : raw.split(',').map((s) => s.trim()).filter(Boolean);
    else args[key] = raw;
  }
  return args;
}

// The pictures of the last look, one shown at a time (GET /frame.jpg, /depth.jpg, /anaglyph.jpg).
const CAMERA_VIEWS = {
  frame: {
    label: 'Frame',
    path: '/frame.jpg',
    alt: 'last annotated observation',
    hint: 'Last labelled frame: left | right camera.',
  },
  depth: {
    label: 'Depth',
    path: '/depth.jpg',
    alt: 'colour depth map of the last observation',
    hint: "Stereo depth from the left camera's view: near = red, far = blue, no depth = black. The left edge is always black: the right camera cannot see it.",
  },
  overlay: {
    label: 'Stereo overlay',
    path: '/anaglyph.jpg',
    alt: 'left image in blue and right image in red, overlaid',
    hint: 'Both rectified images in one (left = blue, right = red). Rows line up, so each point appears twice on one row: the wider the blue/red gap, the nearer it is. Gaps that go up or down mean the stereo calibration is off.',
  },
} as const;
type CameraView = keyof typeof CAMERA_VIEWS;

function RobotPickPage() {
  const [apiUrl, setApiUrl] = useState(() => localStorage.getItem(API_KEY) || DEFAULT_API);
  const [apiDraft, setApiDraft] = useState(apiUrl);
  const [tools, setTools] = useState<ToolSpec[]>([]);
  const [status, setStatus] = useState<Status | null>(null);
  const [robots, setRobots] = useState<RobotsInfo | null>(null);
  const [switching, setSwitching] = useState<string | null>(null);
  const [connError, setConnError] = useState<string | null>(null);
  const [objects, setObjects] = useState<RobotObject[]>([]);
  const [forms, setForms] = useState<Record<string, Record<string, string>>>({});
  const [pending, setPending] = useState<string | null>(null);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [frameTick, setFrameTick] = useState(0);
  const [cameraView, setCameraView] = useState<CameraView>('frame');
  const [pictureMissing, setPictureMissing] = useState(false);
  const [lastPlan, setLastPlan] = useState<{ plan_id: string; object: string } | null>(null);
  const [autoInterval, setAutoInterval] = useState(''); // seconds between looks; blank = as fast as it can
  const [autoError, setAutoError] = useState<string | null>(null);
  const [chat, setChat] = useState<ChatEvent[]>([]);
  const [chatDraft, setChatDraft] = useState('');
  const [chatSending, setChatSending] = useState(false);
  // A send that did not reach Claude; kept apart from the chat, which reloads from the API.
  const [chatNotice, setChatNotice] = useState<string | null>(null);
  const chatList = useRef<HTMLDivElement>(null);
  const chatInput = useRef<HTMLTextAreaElement>(null);
  const chatAtBottom = useRef(true); // follow new steps only while the reader is at the end

  const refresh = useCallback(async () => {
    try {
      const [t, s] = await Promise.all([
        fetch(`${apiUrl}/tools`).then((r) => r.json() as Promise<ToolSpec[]>),
        fetch(`${apiUrl}/status`).then((r) => r.json() as Promise<Status>),
      ]);
      setTools(t);
      setStatus(s);
      setConnError(null);
      // older servers have no /robots: then there is no robot picker
      fetch(`${apiUrl}/robots`)
        .then((r) => (r.ok ? (r.json() as Promise<RobotsInfo>) : null))
        .then((r) => setRobots(r?.robots?.length ? r : null))
        .catch(() => setRobots(null));
      if (!s.busy) {
        const o = (await fetch(`${apiUrl}/objects`).then((r) => r.json())) as { objects?: RobotObject[] };
        setObjects(o.objects ?? []);
      }
    } catch {
      setConnError(`No robot-pick API at ${apiUrl}. Start it with: uv run robot-pick serve`);
      setStatus(null);
    }
  }, [apiUrl]);

  const loadChat = useCallback(async () => {
    try {
      const c = (await fetch(`${apiUrl}/chat`).then((r) => r.json())) as { events?: ChatEvent[] };
      setChat(c.events ?? []);
    } catch {
      /* the connection banner already says the API is away */
    }
  }, [apiUrl]);

  const chatRunning = chatSending || Boolean(status?.chat_running);
  // While Claude works, show each step as it happens.
  useEffect(() => {
    void loadChat();
    if (!chatRunning) return;
    const t = window.setInterval(() => void loadChat(), 700);
    return () => window.clearInterval(t);
  }, [loadChat, chatRunning]);

  // Scroll the chat box itself (never the page), and only while the reader is at the end of it.
  useEffect(() => {
    const el = chatList.current;
    if (el && chatAtBottom.current) el.scrollTop = el.scrollHeight;
  }, [chat, chatRunning]);

  // The box grows with the message, up to a few lines.
  useEffect(() => {
    const el = chatInput.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 128)}px`;
  }, [chatDraft]);

  const sendChat = useCallback(async () => {
    const message = chatDraft.trim();
    if (!message) return;
    setChatDraft('');
    setChatNotice(null);
    setChatSending(true);
    chatAtBottom.current = true;
    setChat((c) => [...c, { kind: 'user', text: message, at: Date.now() / 1000 }]);
    try {
      const r = await fetch(`${apiUrl}/chat`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ message }),
      });
      if (r.status === 409) {
        // Claude was still busy with the last message: nothing was sent, so give the text back.
        const body = (await r.json().catch(() => ({}))) as ToolResult;
        setChatNotice(`Not sent: ${body.error ?? 'Claude is still working on the last message'}`);
        setChatDraft((d) => d || message);
      }
    } catch (e) {
      setChatNotice(`Not sent, robot-pick did not answer (${String(e)})`);
      setChatDraft((d) => d || message);
    }
    setChatSending(false);
    await loadChat();
    setFrameTick((n) => n + 1);
    void refresh();
  }, [apiUrl, chatDraft, loadChat, refresh]);

  const stopArm = useCallback(async () => {
    try {
      const r = (await fetch(`${apiUrl}/stop`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' }).then((x) =>
        x.json(),
      )) as ToolResult;
      if (!r.ok) window.alert(`Stop: ${r.error ?? 'failed'}. Use the terminal: Ctrl+C, or uv run robot-pick arm-hold`);
    } catch (e) {
      window.alert(`Stop could not reach robot-pick (${String(e)}). Use the terminal: Ctrl+C, or uv run robot-pick arm-hold`);
    }
    void refresh();
  }, [apiUrl, refresh]);

  const newChat = useCallback(async () => {
    await fetch(`${apiUrl}/chat/reset`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' }).catch(() => null);
    void loadChat();
  }, [apiUrl, loadChat]);

  // Auto-look can look several times a second, and every look would reload three pictures. Unless live
  // pictures are on, they stay as they are while it runs; your own calls and "Show latest" still update them.
  const [livePictures, setLivePictures] = useState(() => localStorage.getItem(LIVE_PICTURES_KEY) === '1');
  const toggleLivePictures = (on: boolean) => {
    localStorage.setItem(LIVE_PICTURES_KEY, on ? '1' : '0');
    setLivePictures(on);
  };
  const picturesPaused = Boolean(status?.autolook.enabled) && !livePictures;
  const nLooks = status?.n_looks;
  useEffect(() => {
    if (nLooks !== undefined && !picturesPaused) setFrameTick(nLooks);
  }, [nLooks, picturesPaused]);
  const showLatestPictures = () => {
    if (nLooks !== undefined) setFrameTick(nLooks);
  };

  // Poll every second while a call or auto-look runs: a move waiting for 'go', or a new look, shows at once.
  const pollMs = pending || chatSending || status?.autolook.enabled ? 1000 : 5000;
  useEffect(() => {
    void refresh();
    const t = window.setInterval(() => void refresh(), pollMs);
    return () => window.clearInterval(t);
  }, [refresh, pollMs]);

  const call = useCallback(
    async (tool: string, args: Record<string, unknown>) => {
      setPending(tool);
      const t0 = performance.now();
      let result: ToolResult;
      try {
        const r = await fetch(`${apiUrl}/tools/${tool}`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(args),
        });
        result = (await r.json()) as ToolResult;
      } catch (e) {
        result = { ok: false, error: `request failed: ${String(e)}` };
      }
      const entry: LogEntry = {
        id: Date.now(),
        tool,
        args,
        result,
        ms: Math.round(performance.now() - t0),
        at: new Date().toLocaleTimeString(),
      };
      setLog((l) => [entry, ...l].slice(0, 50));
      if (tool === 'plan_grasp' && typeof result.plan_id === 'string') {
        setLastPlan({ plan_id: result.plan_id, object: String(result.object ?? '') });
      }
      if (tool === 'execute') setLastPlan(null);
      setPending(null);
      setFrameTick((n) => n + 1);
      void refresh();
      return result;
    },
    [apiUrl, refresh],
  );

  // Non-tool actions of the API: /rerun (viewer on the host computer) and /reset (forget everything).
  const switchRobot = useCallback(
    async (name: string) => {
      setSwitching(name);
      let result: ToolResult;
      try {
        const r = await fetch(`${apiUrl}/robot`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ name }),
        });
        result = (await r.json()) as ToolResult;
      } catch (e) {
        result = { ok: false, error: `request failed: ${String(e)}` };
      }
      setLog((l) => [{ id: Date.now(), tool: 'switch robot', args: { name }, result, ms: 0, at: new Date().toLocaleTimeString() }, ...l].slice(0, 50));
      setLastPlan(null);
      setSwitching(null);
      setFrameTick((t) => t + 1);
      void refresh();
    },
    [apiUrl, refresh],
  );

  const postAction = useCallback(
    async (path: '/rerun' | '/reset', label: string) => {
      setPending(label);
      const t0 = performance.now();
      let result: ToolResult;
      try {
        const r = await fetch(`${apiUrl}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' });
        result = (await r.json()) as ToolResult;
      } catch (e) {
        result = { ok: false, error: `request failed: ${String(e)}` };
      }
      const entry: LogEntry = {
        id: Date.now(),
        tool: label,
        args: {},
        result,
        ms: Math.round(performance.now() - t0),
        at: new Date().toLocaleTimeString(),
      };
      setLog((l) => [entry, ...l].slice(0, 50));
      if (path === '/reset') setLastPlan(null);
      setPending(null);
      void refresh();
    },
    [apiUrl, refresh],
  );

  const setAutoLook = useCallback(
    async (enabled: boolean) => {
      const raw = autoInterval.trim();
      const interval = raw === '' ? null : Number(raw);
      if (interval !== null && (!Number.isFinite(interval) || interval < 0)) {
        setAutoError('Interval: seconds between looks (e.g. 1), or blank for as fast as possible.');
        return;
      }
      try {
        const r = await fetch(`${apiUrl}/autolook`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ enabled, interval_s: interval }),
        });
        const body = (await r.json()) as ToolResult;
        setAutoError(body.ok ? null : String(body.error));
      } catch (e) {
        setAutoError(`request failed: ${String(e)}`);
      }
      void refresh();
    },
    [apiUrl, autoInterval, refresh],
  );

  const resetMemory = () => {
    if (window.confirm('Forget every object and observation, and clear the Rerun view? The arm does not move.')) {
      void postAction('/reset', 'reset memory');
    }
  };

  const setField = (tool: string, key: string, value: string) =>
    setForms((f) => ({ ...f, [tool]: { ...(f[tool] ?? {}), [key]: value } }));

  const saveApi = () => {
    const url = apiDraft.trim().replace(/\/+$/, '');
    localStorage.setItem(API_KEY, url);
    setApiUrl(url);
  };

  const pictureSrc = useMemo(() => `${apiUrl}${CAMERA_VIEWS[cameraView].path}?t=${frameTick}`, [apiUrl, cameraView, frameTick]);
  const busy = pending !== null || Boolean(status?.busy);
  const lastCall = log[0];
  const lastCallFailed = Boolean(lastCall && !lastCall.result.ok);
  const runningTool = chatRunning ? [...chat].reverse().find((ev) => ev.kind === 'tool' && ev.running) : undefined;
  const sendBlockedReason = !status
    ? 'robot-pick is not connected'
    : chatRunning
      ? 'Claude is still working on the last message'
      : busy
        ? `wait for ${pending ?? 'the running tool'} to finish`
        : chatDraft.trim() === ''
          ? 'type a message first'
          : null;
  const canSend = sendBlockedReason === null;

  return (
    <div className="flex flex-1 flex-col gap-4 p-4 font-mono text-sm">
      {/* status bar: stays at the top while the page scrolls, so STOP is always one click away */}
      <div className="sticky top-0 z-20 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border border-border-default bg-surface-primary px-4 py-3 shadow-sm">
        <Hand size={18} className="text-accent-data" />
        <span className="font-semibold text-text-primary">Robot Pick</span>
        <span
          className={`h-2 w-2 rounded-full ${status ? 'bg-accent-success' : 'bg-accent-danger'}`}
          title={status ? `connected to ${apiUrl}` : `not connected to ${apiUrl}`}
        />
        {status && (
          <>
            <span
              className={`rounded px-2 py-0.5 text-xs font-semibold ${
                status.real ? 'bg-accent-critical-bg text-accent-critical' : 'bg-accent-info-bg text-accent-info'
              }`}
              title={status.real ? 'moves the physical arm; each move waits for "go" in the server terminal' : 'motion only in the digital twin; cameras are real'}
            >
              {status.real ? 'REAL ARM' : 'SIMULATED MOTION'}
            </span>
            {status.real && status.auto && (
              <span
                className="rounded bg-accent-critical px-2 py-0.5 text-xs font-semibold text-surface-base"
                title="started with --auto: moves run without asking for 'go'"
              >
                AUTO: MOVES WITHOUT ASKING
              </span>
            )}
            {robots && (
              <label className="flex items-center gap-1 text-text-secondary" title="each robot has its own arm, cameras and calibration (config.yaml robots:)">
                robot
                <select
                  value={robots.active ?? ''}
                  disabled={busy || chatRunning || switching !== null || Boolean(status.holding)}
                  onChange={(e) => void switchRobot(e.target.value)}
                  className="rounded border border-border-default bg-surface-secondary px-1 py-0.5 text-xs text-text-primary disabled:opacity-50"
                  aria-label="robot"
                >
                  {robots.robots.map((r) => (
                    <option key={r.name} value={r.name}>
                      {r.name} ({r.arm_id}){r.connected ? '' : ' - not connected'}
                    </option>
                  ))}
                </select>
                {switching && <Loader2 size={12} className="animate-spin" />}
              </label>
            )}
            <span className="text-text-secondary">detector {status.backend}</span>
            <span className="text-text-secondary">holding {status.holding ?? 'nothing'}</span>
          </>
        )}
        {busy && (
          <span className="flex items-center gap-1 text-accent-warning">
            <Terminal size={14} />
            {pending ?? 'busy'} running…
          </span>
        )}
        <div className="ml-auto">
          <button
            type="button"
            disabled={!status}
            onClick={() => void stopArm()}
            title="hold the arm where it is (torque stays on), stop Claude, refuse every move until the next request"
            className="flex items-center gap-1.5 rounded bg-accent-critical px-3 py-1.5 text-xs font-bold text-surface-base hover:opacity-90 disabled:opacity-40"
          >
            <OctagonX size={14} /> STOP
          </button>
        </div>
      </div>
      {connError && (
        <div className="flex flex-col gap-2 rounded-lg border border-accent-danger bg-accent-critical-bg px-4 py-3 text-accent-danger">
          {connError}
          <div className="text-xs text-text-secondary">Running it somewhere else? Change the address:</div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              value={apiDraft}
              onChange={(e) => setApiDraft(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && saveApi()}
              className="w-64 max-w-full rounded border border-border-default bg-surface-secondary px-2 py-1 text-xs text-text-primary"
              aria-label="robot-pick API URL"
            />
            <button
              type="button"
              onClick={() => {
                saveApi();
                void refresh();
              }}
              className="flex items-center gap-1 rounded border border-border-default bg-surface-secondary px-2 py-1 text-xs hover:bg-surface-tertiary"
              title="save the address and reconnect"
            >
              <RefreshCw size={12} /> Reconnect
            </button>
          </div>
        </div>
      )}

      {(() => {
        const active = robots?.robots.find((r) => r.active);
        const problems = active ? robotProblems(active, robots!.arm_api_answering) : [];
        if (!active || !problems.length) return null;
        return (
          <div className="rounded-lg border border-accent-warning bg-accent-warning/10 px-4 py-2 text-xs text-text-secondary" role="status">
            <div className="mb-1 font-semibold text-accent-warning">
              {active.name}: not ready for looks and picks {active.description ? `(${active.description})` : ''}
            </div>
            <ul className="list-inside list-disc">
              {problems.map((p) => (
                <li key={p}>{p}</li>
              ))}
            </ul>
          </div>
        );
      })()}

      {status?.awaiting_go && (
        <div className="flex items-start gap-3 rounded-lg border-2 border-accent-warning bg-accent-warning/15 px-4 py-3" role="alert">
          <Terminal size={20} className="mt-0.5 shrink-0 text-accent-warning" />
          <div>
            <div className="font-semibold text-accent-warning">
              Waiting for you: type <kbd className="rounded bg-surface-secondary px-1">go</kbd> and Enter in the terminal
              running <code>robot-pick serve</code> (anything else cancels)
            </div>
            <div className="mt-1 text-xs text-text-secondary">{status.awaiting_go.move ?? status.awaiting_go.prompt}</div>
          </div>
        </div>
      )}

      {status && !status.real && (
        <div className="rounded-lg border border-accent-info bg-accent-info-bg px-4 py-2 text-xs text-text-secondary">
          <span className="font-semibold text-accent-info">Simulated motion:</span> the physical arm does not move; moves
          run in the digital twin (cameras are real). To move the arm, stop the server and start it with{' '}
          <code className="text-text-primary">uv run robot-pick serve --real</code>. Each move then waits for{' '}
          <code className="text-text-primary">go</code> in that terminal, and this page shows which move is waiting.
        </div>
      )}

      {/* camera and objects on the left; controls and chat on the right (first on phones) */}
      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="order-2 flex flex-col gap-4 lg:order-1">
          {/* one camera view at a time: only the tab you look at is downloaded */}
          <section className="rounded-lg border border-border-default bg-surface-primary p-3">
            <div className="mb-2 flex flex-wrap items-center gap-2 text-text-secondary">
              <div className="flex rounded border border-border-default text-xs" role="tablist" aria-label="camera view">
                {(Object.keys(CAMERA_VIEWS) as CameraView[]).map((v) => (
                  <button
                    key={v}
                    type="button"
                    role="tab"
                    aria-selected={cameraView === v}
                    onClick={() => setCameraView(v)}
                    className={`px-3 py-1 first:rounded-l last:rounded-r ${
                      cameraView === v ? 'bg-accent-success-bg text-text-primary' : 'text-text-secondary hover:bg-surface-tertiary'
                    }`}
                  >
                    {CAMERA_VIEWS[v].label}
                  </button>
                ))}
              </div>
              {picturesPaused && (
                <span className="flex items-center gap-1.5 text-xs text-text-muted">
                  paused during auto-look
                  <button
                    type="button"
                    onClick={showLatestPictures}
                    title="load the latest look once (turn on live pictures to follow every look)"
                    className="rounded border border-border-default px-1.5 py-0.5 text-text-primary hover:bg-surface-tertiary"
                  >
                    Show latest
                  </button>
                </span>
              )}
              <button
                type="button"
                disabled={busy || !status}
                onClick={() => void call('look', { look_for: [] })}
                title="look from wherever the arm is: it does not move, and pictures and depth work without the arm"
                className="ml-auto flex items-center gap-1 rounded bg-accent-success-bg px-2 py-1 text-xs text-text-primary disabled:opacity-40"
              >
                <Search size={12} /> Look again
              </button>
            </div>
            <p className="mb-2 text-[11px] leading-snug text-text-muted">{CAMERA_VIEWS[cameraView].hint}</p>
            {pictureMissing && <div className="rounded bg-surface-secondary px-3 py-10 text-center text-text-muted">No observation yet.</div>}
            <img
              src={pictureSrc}
              alt={CAMERA_VIEWS[cameraView].alt}
              className={`w-full rounded bg-surface-secondary ${pictureMissing ? 'hidden' : ''}`}
              onError={() => setPictureMissing(true)}
              onLoad={() => setPictureMissing(false)}
            />
          </section>

          <section className="rounded-lg border border-border-default bg-surface-primary p-3">
            <div className="mb-2 text-text-secondary">Objects in memory</div>
            {lastPlan && (
              <div className="mb-2 flex items-center gap-2 rounded bg-accent-success-bg px-3 py-2">
                <span>
                  Plan {lastPlan.plan_id} for {lastPlan.object} is ready.
                </span>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void call('execute', { plan_id: lastPlan.plan_id })}
                  className="ml-auto flex items-center gap-1 rounded bg-accent-success px-2 py-1 text-xs font-semibold text-surface-base disabled:opacity-40"
                >
                  <Play size={12} /> Execute
                </button>
              </div>
            )}
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-text-muted">
                  <tr>
                    <th className="px-2 py-1">id</th>
                    <th className="px-2 py-1">object</th>
                    <th className="px-2 py-1">status</th>
                    <th className="px-2 py-1">where</th>
                    <th className="px-2 py-1">size cm</th>
                    <th className="px-2 py-1">seen</th>
                    <th className="px-2 py-1" />
                  </tr>
                </thead>
                <tbody>
                  {objects.length === 0 && (
                    <tr>
                      <td colSpan={7} className="px-2 py-3 text-text-muted">
                        Nothing remembered yet: press “Look again”.
                      </td>
                    </tr>
                  )}
                  {objects.map((o) => (
                    <tr key={o.id} className="border-t border-border-subtle">
                      <td className="px-2 py-1 text-text-muted">#{o.id}</td>
                      <td className="px-2 py-1">
                        {o.colour && !o.label.includes(o.colour) ? `${o.colour} ` : ''}
                        {o.label}
                      </td>
                      <td className="px-2 py-1">
                        <span className={`rounded px-1.5 py-0.5 ${STATUS_STYLE[o.status]}`}>{o.status}</span>
                      </td>
                      <td className={`px-2 py-1 ${o.reachable ? '' : 'text-accent-warning'}`}>{o.position_hint}</td>
                      <td className="px-2 py-1 text-text-secondary">{o.size_cm.slice(0, 3).join(' × ')}</td>
                      <td className="px-2 py-1 text-text-secondary">{o.age_s} s ago</td>
                      <td className="px-2 py-1">
                        <button
                          type="button"
                          disabled={busy || o.status === 'gone'}
                          onClick={() => void call('plan_grasp', { object_id: o.id })}
                          className="rounded border border-border-default px-2 py-0.5 hover:bg-surface-tertiary disabled:opacity-40"
                          title={o.reachable ? 'plan a grasp (no motion)' : 'out of reach: the plan will say so'}
                        >
                          Plan grasp
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>

        <div className="order-1 flex flex-col gap-4 lg:sticky lg:top-20 lg:order-2 lg:max-h-[calc(100dvh-6rem)] lg:overflow-y-auto">
          {/* the arm's main moves; Open Rerun and Reset memory act on what the robot remembers */}
          <section className="flex flex-col gap-2 rounded-lg border border-border-default bg-surface-primary p-3">
            <div className="flex flex-wrap gap-2">
              {(
                [
                  { label: 'Look', icon: Search, title: 'move to the view pose (real arm) and look with both cameras', run: () => call('refresh_view', { look_for: [] }) },
                  { label: 'Scan work area', icon: Radar, title: 'visit viewpoints around the base and look from each, then return to the view pose', run: () => call('scan_workspace', { look_for: [] }) },
                  { label: 'Home', icon: House, title: 'move the arm to its home pose', run: () => call('go_home', {}) },
                ] as const
              ).map(({ label, icon: Icon, title, run }) => (
                <button
                  key={label}
                  type="button"
                  disabled={busy || !status}
                  onClick={() => void run()}
                  title={title}
                  className="flex items-center gap-1.5 rounded border border-border-default bg-surface-secondary px-3 py-1.5 text-xs text-text-primary hover:bg-surface-tertiary disabled:opacity-40"
                >
                  <Icon size={14} /> {label}
                </button>
              ))}
              <div className="ml-auto flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={busy || !status}
                  onClick={() => void postAction('/rerun', 'open Rerun')}
                  title="open the Rerun 3D viewer on the computer running robot-pick serve: point cloud, objects, live arm"
                  className="flex items-center gap-1.5 rounded border border-border-default bg-surface-secondary px-3 py-1.5 text-xs text-text-primary hover:bg-surface-tertiary disabled:opacity-40"
                >
                  <Box size={14} /> Open Rerun
                </button>
                <button
                  type="button"
                  disabled={busy || !status}
                  onClick={resetMemory}
                  title="forget every object and observation, clear the Rerun view (the arm does not move)"
                  className="flex items-center gap-1.5 rounded border border-accent-danger px-3 py-1.5 text-xs text-accent-danger hover:bg-accent-critical-bg disabled:opacity-40"
                >
                  <Trash2 size={14} /> Reset memory
                </button>
              </div>
            </div>
            <div className="flex flex-wrap">
              <div className="flex items-center gap-2 rounded border border-border-default bg-surface-secondary px-2 py-1">
                <label className="flex cursor-pointer items-center gap-1.5 text-xs text-text-primary" title="look again and again from where the arm is (the arm does not move); buttons and tools still work and go first">
                  <input
                    type="checkbox"
                    role="switch"
                    checked={Boolean(status?.autolook.enabled)}
                    disabled={!status}
                    onChange={(e) => void setAutoLook(e.target.checked)}
                    className="accent-accent-success"
                  />
                  <Eye size={14} /> Auto-look
                </label>
                <input
                  value={autoInterval}
                  onChange={(e) => setAutoInterval(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && status?.autolook.enabled && void setAutoLook(true)}
                  placeholder="asap"
                  inputMode="decimal"
                  aria-label="seconds between looks (blank = as fast as possible)"
                  title="seconds between looks; blank = as fast as possible (Enter applies while on)"
                  className="w-14 rounded border border-border-default bg-surface-primary px-1.5 py-0.5 text-xs text-text-primary"
                />
                <span className="text-[11px] text-text-muted">s</span>
                <label
                  className="flex cursor-pointer items-center gap-1.5 border-l border-border-default pl-2 text-xs text-text-primary"
                  title="reload the frame, depth map and stereo overlay after every auto look (three downloads per look); off: they stay as they are while auto-look runs"
                >
                  <input
                    type="checkbox"
                    role="switch"
                    checked={livePictures}
                    onChange={(e) => toggleLivePictures(e.target.checked)}
                    className="accent-accent-success"
                  />
                  <Images size={14} /> live pictures
                </label>
              </div>
            </div>
            {(status?.autolook.enabled || autoError) && (
              <div className={`text-[11px] leading-snug ${autoError || status?.autolook.error ? 'text-accent-danger' : 'text-text-secondary'}`}>
                {autoError ??
                  (status?.autolook.error
                    ? `Auto-look is retrying: ${status.autolook.error}`
                    : `Auto-look on (${status?.autolook.interval_s ? `every ${status.autolook.interval_s} s` : 'as fast as possible'}): ${status?.autolook.count ?? 0} looks${
                        status?.autolook.last_ms ? `, last took ${(status.autolook.last_ms / 1000).toFixed(1)} s` : ''
                      }. The arm does not move; Look, Scan, Home and the tools still work and go first.`)}
              </div>
            )}
          </section>

          {/* chat: tell Claude what to do; it runs the tools itself */}
          <section className="flex flex-col gap-2 rounded-lg border border-border-default bg-surface-primary p-3">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-text-secondary">
              <MessageSquare size={14} className="text-accent-data" />
              <span>Chat with Claude</span>
              <span className="text-[11px] text-text-muted">
                {status?.real
                  ? status.auto
                    ? 'it moves the real arm without asking; STOP holds it'
                    : "it moves the real arm; each move waits for 'go' in the terminal"
                  : 'moves run in the digital twin'}
              </span>
              {status?.stopped && <span className="text-xs font-semibold text-accent-danger">stopped: the next message or tool clears it</span>}
              <button
                type="button"
                disabled={chatRunning || chat.length === 0}
                onClick={() => void newChat()}
                className="ml-auto rounded border border-border-default px-2 py-0.5 text-xs hover:bg-surface-tertiary disabled:opacity-40"
              >
                New chat
              </button>
            </div>
            <div
              ref={chatList}
              onScroll={(e) => {
                const el = e.currentTarget;
                chatAtBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
              }}
              aria-live="polite"
              className="flex max-h-[min(28rem,60vh)] min-h-[6rem] flex-col gap-2 overflow-y-auto rounded bg-surface-base p-2"
            >
              {chat.length === 0 && !chatRunning && (
                <div className="m-auto flex flex-col items-center gap-2 py-2 text-center text-xs text-text-muted">
                  <span>Tell Claude what to do: it looks, plans and moves with the same tools as the buttons above.</span>
                  <div className="flex flex-wrap justify-center gap-1.5">
                    {CHAT_SUGGESTIONS.map((s) => (
                      <button
                        key={s}
                        type="button"
                        onClick={() => {
                          setChatDraft(s);
                          chatInput.current?.focus();
                        }}
                        className="rounded-full border border-border-default bg-surface-secondary px-3 py-1 text-text-primary hover:bg-surface-tertiary"
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {chat.map((ev, i) => (
                <ChatLine key={`${ev.at}-${i}`} ev={ev} />
              ))}
              {chatRunning && (
                <div className="flex items-center gap-2 px-1 text-xs text-accent-warning">
                  <Loader2 size={12} className="animate-spin" />
                  <span>Claude is working{runningTool ? `: ${toolLabel(runningTool.name)}` : ''}…</span>
                  <button
                    type="button"
                    onClick={() => void stopArm()}
                    title="stop Claude and hold the arm where it is (the same as STOP above)"
                    className="ml-auto flex items-center gap-1 rounded bg-accent-critical px-2 py-0.5 font-semibold text-surface-base hover:opacity-90"
                  >
                    <OctagonX size={12} /> Stop
                  </button>
                </div>
              )}
            </div>
            {chatNotice && (
              <div className="text-xs text-accent-danger" role="alert">
                {chatNotice}
              </div>
            )}
            <form
              className="flex items-end gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                if (canSend) void sendChat();
              }}
            >
              <textarea
                ref={chatInput}
                rows={1}
                value={chatDraft}
                onChange={(e) => setChatDraft(e.target.value)}
                onKeyDown={(e) => {
                  // Enter sends, Shift+Enter starts a new line; Enter that confirms an IME composition does neither.
                  if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    if (canSend) void sendChat();
                  }
                }}
                placeholder="Message Claude (Enter sends, Shift+Enter for a new line)"
                aria-label="message to Claude"
                className="min-w-0 flex-1 resize-none rounded border border-border-default bg-surface-secondary px-3 py-2 font-sans text-sm leading-snug text-text-primary"
              />
              <button
                type="submit"
                disabled={!canSend}
                title={sendBlockedReason ?? 'send to Claude'}
                className="flex items-center gap-1.5 rounded bg-accent-success px-4 py-2 text-xs font-semibold text-surface-base disabled:opacity-40"
              >
                <Send size={14} /> Send
              </button>
            </form>
          </section>
        </div>
      </div>

      {/* advanced: the call log (results of every button and tool) on top, then a form per tool; closed by default */}
      <details className={`group rounded-lg border bg-surface-primary ${lastCallFailed ? 'border-accent-danger' : 'border-border-default'}`}>
        <summary className="flex cursor-pointer list-none flex-wrap items-center gap-x-2 gap-y-1 px-3 py-2 text-text-secondary [&::-webkit-details-marker]:hidden">
          <ChevronRight size={14} className="transition-transform group-open:rotate-90" />
          <span>Advanced</span>
          <span className="text-[11px] text-text-muted">calls, tools, API address</span>
          <span
            className={`ml-auto min-w-0 truncate text-xs ${lastCallFailed ? 'font-semibold text-accent-danger' : 'text-text-muted'}`}
            title={lastCall?.result.error}
          >
            {lastCall
              ? `${log.length} ${log.length === 1 ? 'call' : 'calls'} · last: ${toolLabel(lastCall.tool)} ${lastCall.result.ok ? 'ok' : `failed${lastCall.result.error ? `: ${lastCall.result.error}` : ''}`}`
              : 'no calls yet'}
          </span>
        </summary>
        <div className="flex flex-col gap-4 border-t border-border-subtle p-3">
          <section>
            <div className="mb-2 text-text-secondary">Calls</div>
            {/* a fixed window one call tall: newer calls push older ones down, and scrolling moves one call at a time */}
            {log.length === 0 && <div className="text-text-muted">No calls yet.</div>}
            <div className={`flex snap-y snap-mandatory flex-col gap-2 overflow-y-auto ${log.length ? 'h-80' : 'hidden'}`}>
              {log.map((e) => (
                <details key={e.id} className="shrink-0 snap-start rounded border border-border-subtle bg-surface-secondary p-2" open={e === log[0]}>
                  <summary className="cursor-pointer">
                    <span className={e.result.ok ? 'text-accent-success' : 'text-accent-danger'}>
                      {e.result.ok ? 'ok' : 'failed'}
                    </span>{' '}
                    {e.tool}({JSON.stringify(e.args)}) <span className="text-text-muted">{e.at}, {e.ms} ms</span>
                    {e.result.error && <div className="text-accent-danger">{e.result.error}</div>}
                  </summary>
                  <pre className="mt-1 max-h-60 overflow-auto whitespace-pre-wrap text-[11px] text-text-secondary">
                    {JSON.stringify(e.result, null, 1)}
                  </pre>
                </details>
              ))}
            </div>
          </section>

          <section>
            <div className="mb-2 text-text-secondary">Tools</div>
            <div className="flex flex-col gap-3">
              {tools.map((spec) => {
                const props = Object.entries(spec.input_schema.properties);
                return (
                  <form
                    key={spec.name}
                    className="rounded border border-border-subtle bg-surface-secondary p-2"
                    onSubmit={(e) => {
                      e.preventDefault();
                      void call(spec.name, argsFromForm(spec, forms[spec.name] ?? {}));
                    }}
                  >
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-accent-data">{spec.name}</span>
                      {props.map(([key, prop]) => (
                        <input
                          key={key}
                          value={forms[spec.name]?.[key] ?? ''}
                          onChange={(e) => setField(spec.name, key, e.target.value)}
                          placeholder={prop.type === 'array' ? `${key} (comma separated)` : key}
                          inputMode={prop.type === 'integer' ? 'numeric' : undefined}
                          className="min-w-0 flex-1 rounded border border-border-default bg-surface-primary px-2 py-1 text-xs text-text-primary"
                        />
                      ))}
                      <button
                        type="submit"
                        disabled={busy || !status}
                        className="ml-auto rounded bg-accent-success-bg px-2 py-1 text-xs text-text-primary disabled:opacity-40"
                      >
                        Run
                      </button>
                    </div>
                    <p className="mt-1 text-[11px] leading-snug text-text-muted">{spec.description}</p>
                  </form>
                );
              })}
            </div>
          </section>

          <section>
            <div className="mb-2 text-text-secondary">robot-pick API address</div>
            <div className="flex flex-wrap items-center gap-2">
              <input
                value={apiDraft}
                onChange={(e) => setApiDraft(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && saveApi()}
                className="w-64 max-w-full rounded border border-border-default bg-surface-secondary px-2 py-1 text-xs text-text-primary"
                aria-label="robot-pick API URL"
              />
              <button
                type="button"
                onClick={() => {
                  saveApi();
                  void refresh();
                }}
                className="flex items-center gap-1 rounded border border-border-default bg-surface-secondary px-2 py-1 text-xs hover:bg-surface-tertiary"
                title="save the address and reconnect"
              >
                <RefreshCw size={12} /> Reconnect
              </button>
            </div>
          </section>
        </div>
      </details>
    </div>
  );
}

export default RobotPickPage;
