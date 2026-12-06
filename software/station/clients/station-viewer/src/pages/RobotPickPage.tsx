import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Box, Eye, Hand, House, MessageSquare, OctagonX, Play, Radar, RefreshCw, Search, Send, Terminal, Trash2 } from 'lucide-react';

// Talks to the robot-pick tools API (software/station/examples/robot-pick: `uv run robot-pick serve`).
// The tool forms are built from GET /tools, so every tool the API offers can be called from here.

const DEFAULT_API = 'http://127.0.0.1:8030';
const API_KEY = 'robotPick.apiUrl';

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

// One step of a chat: what Claude said, or a tool it ran (open it for the full result).
function ChatLine({ ev }: { ev: ChatEvent }) {
  if (ev.kind === 'user')
    return <div className="ml-auto max-w-[80%] rounded-lg bg-accent-info-bg px-3 py-2 text-text-primary">{ev.text}</div>;
  if (ev.kind === 'reply')
    return <div className="max-w-[80%] rounded-lg bg-surface-secondary px-3 py-2 text-text-primary">{ev.text}</div>;
  if (ev.kind === 'error')
    return <div className="max-w-[90%] rounded-lg bg-accent-critical-bg px-3 py-2 text-accent-danger">{ev.text}</div>;
  if (ev.kind === 'claude') return <div className="px-1 text-xs italic text-text-secondary">{ev.text}</div>;
  const state = ev.running ? 'running…' : ev.ok ? 'ok' : 'failed';
  const colour = ev.running ? 'text-accent-warning' : ev.ok ? 'text-accent-success' : 'text-accent-danger';
  const why = !ev.running && !ev.ok ? (ev.result?.error ?? ev.result?.reason ?? ev.result?.status) : null;
  return (
    <details className="px-1 text-xs">
      <summary className="cursor-pointer text-text-secondary">
        <span className={colour}>{state}</span> {ev.name}({JSON.stringify(ev.input ?? {})})
        {why != null && <span className="text-accent-danger"> {String(why)}</span>}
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

interface ImagePanelProps {
  title: string;
  hint: string;
  src: string;
  alt: string;
}

// One picture from the API (/depth.jpg, /anaglyph.jpg); hidden until the first observation exists.
function ImagePanel({ title, hint, src, alt }: ImagePanelProps) {
  const [missing, setMissing] = useState(false);
  return (
    <section className="rounded-lg border border-border-default bg-surface-primary p-3">
      <div className="mb-1 text-text-secondary">{title}</div>
      <p className="mb-2 text-[11px] leading-snug text-text-muted">{hint}</p>
      {missing && <div className="rounded bg-surface-secondary px-3 py-6 text-center text-text-muted">No observation yet.</div>}
      <img
        src={src}
        alt={alt}
        className={`w-full rounded bg-surface-secondary ${missing ? 'hidden' : ''}`}
        onError={() => setMissing(true)}
        onLoad={() => setMissing(false)}
      />
    </section>
  );
}

function RobotPickPage() {
  const [apiUrl, setApiUrl] = useState(() => localStorage.getItem(API_KEY) || DEFAULT_API);
  const [apiDraft, setApiDraft] = useState(apiUrl);
  const [tools, setTools] = useState<ToolSpec[]>([]);
  const [status, setStatus] = useState<Status | null>(null);
  const [connError, setConnError] = useState<string | null>(null);
  const [objects, setObjects] = useState<RobotObject[]>([]);
  const [forms, setForms] = useState<Record<string, Record<string, string>>>({});
  const [pending, setPending] = useState<string | null>(null);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [frameTick, setFrameTick] = useState(0);
  const [lastPlan, setLastPlan] = useState<{ plan_id: string; object: string } | null>(null);
  const [autoInterval, setAutoInterval] = useState(''); // seconds between looks; blank = as fast as it can
  const [autoError, setAutoError] = useState<string | null>(null);
  const [chat, setChat] = useState<ChatEvent[]>([]);
  const [chatDraft, setChatDraft] = useState('');
  const [chatSending, setChatSending] = useState(false);
  const chatEnd = useRef<HTMLDivElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [t, s] = await Promise.all([
        fetch(`${apiUrl}/tools`).then((r) => r.json() as Promise<ToolSpec[]>),
        fetch(`${apiUrl}/status`).then((r) => r.json() as Promise<Status>),
      ]);
      setTools(t);
      setStatus(s);
      setConnError(null);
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

  useEffect(() => {
    chatEnd.current?.scrollIntoView({ block: 'nearest' });
  }, [chat.length]);

  const sendChat = useCallback(async () => {
    const message = chatDraft.trim();
    if (!message) return;
    setChatDraft('');
    setChatSending(true);
    setChat((c) => [...c, { kind: 'user', text: message, at: Date.now() / 1000 }]);
    try {
      await fetch(`${apiUrl}/chat`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ message }),
      });
    } catch (e) {
      setChat((c) => [...c, { kind: 'error', text: `request failed: ${String(e)}`, at: Date.now() / 1000 }]);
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

  const nLooks = status?.n_looks;
  useEffect(() => {
    if (nLooks !== undefined) setFrameTick(nLooks);
  }, [nLooks]);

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

  const frameSrc = useMemo(() => `${apiUrl}/frame.jpg?t=${frameTick}`, [apiUrl, frameTick]);
  const depthSrc = useMemo(() => `${apiUrl}/depth.jpg?t=${frameTick}`, [apiUrl, frameTick]);
  const anaglyphSrc = useMemo(() => `${apiUrl}/anaglyph.jpg?t=${frameTick}`, [apiUrl, frameTick]);
  const busy = pending !== null || Boolean(status?.busy);

  return (
    <div className="flex flex-1 flex-col gap-4 p-4 font-mono text-sm">
      {/* connection + mode */}
      <div className="flex flex-wrap items-center gap-3 rounded-lg border border-border-default bg-surface-primary px-4 py-3">
        <Hand size={18} className="text-accent-data" />
        <span className="font-semibold text-text-primary">Robot Pick</span>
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
        <div className="ml-auto flex items-center gap-2">
          <button
            type="button"
            disabled={!status}
            onClick={() => void stopArm()}
            title="hold the arm where it is (torque stays on), stop Claude, refuse every move until the next request"
            className="flex items-center gap-1.5 rounded bg-accent-critical px-3 py-1.5 text-xs font-bold text-surface-base hover:opacity-90 disabled:opacity-40"
          >
            <OctagonX size={14} /> STOP
          </button>
          <input
            value={apiDraft}
            onChange={(e) => setApiDraft(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && saveApi()}
            className="w-64 rounded border border-border-default bg-surface-secondary px-2 py-1 text-xs text-text-primary"
            aria-label="robot-pick API URL"
          />
          <button
            type="button"
            onClick={() => {
              saveApi();
              void refresh();
            }}
            className="rounded border border-border-default bg-surface-secondary p-1.5 hover:bg-surface-tertiary"
            title="Reconnect"
          >
            <RefreshCw size={14} />
          </button>
        </div>
      </div>
      {connError && (
        <div className="rounded-lg border border-accent-danger bg-accent-critical-bg px-4 py-3 text-accent-danger">
          {connError}
        </div>
      )}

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

      {(status?.autolook.enabled || autoError) && (
        <div className={`text-xs ${autoError || status?.autolook.error ? 'text-accent-danger' : 'text-text-secondary'}`}>
          {autoError ??
            (status?.autolook.error
              ? `Auto-look is retrying: ${status.autolook.error}`
              : `Auto-look on (${status?.autolook.interval_s ? `every ${status.autolook.interval_s} s` : 'as fast as possible'}): ${status?.autolook.count ?? 0} looks${
                  status?.autolook.last_ms ? `, last took ${(status.autolook.last_ms / 1000).toFixed(1)} s` : ''
                }. The arm does not move; Look, Scan, Home and the tools still work and go first.`)}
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

      {/* chat: tell Claude what to do; it runs the tools itself */}
      <section className="flex flex-col gap-2 rounded-lg border border-border-default bg-surface-primary p-3">
        <div className="flex items-center gap-2 text-text-secondary">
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
        <div className="flex max-h-80 min-h-[4rem] flex-col gap-1.5 overflow-y-auto rounded bg-surface-base p-2">
          {chat.length === 0 && (
            <div className="text-xs text-text-muted">Try: “pick the red strawberry”, “what do you see?”, “go home”.</div>
          )}
          {chat.map((ev, i) => (
            <ChatLine key={`${ev.at}-${i}`} ev={ev} />
          ))}
          {chatRunning && <div className="px-1 text-xs text-accent-warning">Claude is working…</div>}
          <div ref={chatEnd} />
        </div>
        <form
          className="flex gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            void sendChat();
          }}
        >
          <input
            value={chatDraft}
            onChange={(e) => setChatDraft(e.target.value)}
            placeholder="pick the red strawberry"
            aria-label="message to Claude"
            className="min-w-0 flex-1 rounded border border-border-default bg-surface-secondary px-3 py-2 text-text-primary"
          />
          <button
            type="submit"
            disabled={!status || chatRunning || (busy && !chatRunning) || chatDraft.trim() === ''}
            className="flex items-center gap-1.5 rounded bg-accent-success px-4 py-2 text-xs font-semibold text-surface-base disabled:opacity-40"
          >
            <Send size={14} /> Send
          </button>
        </form>
      </section>

      {/* main actions */}
      <div className="flex flex-wrap gap-2 rounded-lg border border-border-default bg-surface-primary px-4 py-3">
        {(
          [
            { label: 'Look', icon: Search, title: 'move to the view pose (real arm) and look with both cameras', run: () => call('refresh_view', { look_for: [] }) },
            { label: 'Scan work area', icon: Radar, title: 'visit viewpoints around the base and look from each, then return to the view pose', run: () => call('scan_workspace', { look_for: [] }) },
            { label: 'Home', icon: House, title: 'move the arm to its home pose', run: () => call('go_home', {}) },
            { label: 'Open Rerun', icon: Box, title: 'open the Rerun 3D viewer on the computer running robot-pick serve: point cloud, objects, live arm', run: () => postAction('/rerun', 'open Rerun') },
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
        </div>
        <button
          type="button"
          disabled={busy || !status}
          onClick={resetMemory}
          title="forget every object and observation, clear the Rerun view (the arm does not move)"
          className="ml-auto flex items-center gap-1.5 rounded border border-accent-danger px-3 py-1.5 text-xs text-accent-danger hover:bg-accent-critical-bg disabled:opacity-40"
        >
          <Trash2 size={14} /> Reset memory
        </button>
      </div>

      <div className="grid gap-4 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        {/* left: frame + objects */}
        <div className="flex flex-col gap-4">
          <section className="rounded-lg border border-border-default bg-surface-primary p-3">
            <div className="mb-2 flex items-center gap-2 text-text-secondary">
              <span>Last labelled frame (left | right camera)</span>
              <button
                type="button"
                disabled={busy || !status}
                onClick={() => void call('refresh_view', { look_for: [] })}
                className="ml-auto flex items-center gap-1 rounded bg-accent-success-bg px-2 py-1 text-xs text-text-primary disabled:opacity-40"
              >
                <Search size={12} /> Look again
              </button>
            </div>
            <img
              src={frameSrc}
              alt="last annotated observation"
              className="w-full rounded bg-surface-secondary"
              onError={(e) => ((e.target as HTMLImageElement).style.visibility = 'hidden')}
              onLoad={(e) => ((e.target as HTMLImageElement).style.visibility = 'visible')}
            />
          </section>

          <div className="grid gap-4 md:grid-cols-2">
            <ImagePanel
              title="Depth map"
              hint="Stereo depth from the left camera's view: near = red, far = blue, no depth = black. The left edge is always black: the right camera cannot see it."
              src={depthSrc}
              alt="colour depth map of the last observation"
            />
            <ImagePanel
              title="Stereo overlay (left = blue, right = red)"
              hint="Both rectified images in one. Rows line up, so each point appears twice on one row: the wider the blue/red gap, the nearer it is. Gaps that go up or down mean the stereo calibration is off."
              src={anaglyphSrc}
              alt="left image in blue and right image in red, overlaid"
            />
          </div>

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

        {/* right: every tool + log */}
        <div className="flex flex-col gap-4">
          <section className="rounded-lg border border-border-default bg-surface-primary p-3">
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

          <section className="rounded-lg border border-border-default bg-surface-primary p-3">
            <div className="mb-2 text-text-secondary">Calls</div>
            <div className="flex max-h-[32rem] flex-col gap-2 overflow-y-auto">
              {log.length === 0 && <div className="text-text-muted">No calls yet.</div>}
              {log.map((e) => (
                <details key={e.id} className="rounded border border-border-subtle bg-surface-secondary p-2" open={e === log[0]}>
                  <summary className="cursor-pointer">
                    <span className={e.result.ok ? 'text-accent-success' : 'text-accent-danger'}>
                      {e.result.ok ? 'ok' : 'failed'}
                    </span>{' '}
                    {e.tool}({JSON.stringify(e.args)}) <span className="text-text-muted">{e.at}, {e.ms} ms</span>
                    {e.result.error && <div className="text-accent-danger">{e.result.error}</div>}
                  </summary>
                  <pre className="mt-1 max-h-64 overflow-auto whitespace-pre-wrap text-[11px] text-text-secondary">
                    {JSON.stringify(e.result, null, 1)}
                  </pre>
                </details>
              ))}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

export default RobotPickPage;
