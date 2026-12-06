import { expect, it } from 'vitest';
import { MockRobotPick, type MockChatEvent } from './robot-pick';

// The chat and STOP of the mock robot-pick API, shaped like robot_pick/app/api.py's.

const post = (api: MockRobotPick, path: string, body: unknown = {}) =>
  api.handle('POST', path, JSON.stringify(body)).then((r) => ({ status: r.status, ...JSON.parse(r.body) }));
const get = (api: MockRobotPick, path: string) => api.handle('GET', path, '').then((r) => JSON.parse(r.body));
const steps = (events: MockChatEvent[]) => events.filter((e) => e.kind === 'tool').map((e) => e.name);

it('a pick message runs find, plan and execute, and shows each step', async () => {
  const api = new MockRobotPick({ delayScale: 0 });
  const r = await post(api, '/chat', { message: 'pick the red ball' });
  expect(r.ok).toBe(true);
  expect(r.reply).toBe('Picked up the red ball.');
  expect(steps(r.events)).toEqual(['find_objects', 'plan_grasp', 'execute']);
  expect(r.events[0]).toMatchObject({ kind: 'user', text: 'pick the red ball' });
  expect(r.events.at(-1)).toMatchObject({ kind: 'reply' });
  expect(r.events.filter((e: MockChatEvent) => e.kind === 'tool').every((e: MockChatEvent) => e.running === false && e.ok)).toBe(true);
  expect((await get(api, '/status')).holding).toBe('ball');
  expect((await get(api, '/chat')).events).toEqual(r.events);
  api.stop();
});

it('says why an object cannot be picked, like the real planner', async () => {
  const api = new MockRobotPick({ delayScale: 0 });
  expect((await post(api, '/chat', { message: 'grab the cup' })).reply).toMatch(/wider than the jaws/);
  expect((await post(api, '/chat', { message: 'pick the cube' })).reply).toMatch(/too far to reach/);
  api.stop();
});

it('STOP ends the chat mid-pick and refuses moves until the next request', async () => {
  const api = new MockRobotPick({ delayScale: 0.05 });
  const pending = post(api, '/chat', { message: 'pick the red ball' });
  while (!(await get(api, '/chat')).events.some((e: MockChatEvent) => e.name === 'plan_grasp')) {
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  expect((await get(api, '/status')).chat_running).toBe(true);
  expect((await post(api, '/stop')).ok).toBe(true);
  const r = await pending;
  expect(r.reply).toBe('Stopped: the arm is held where it is.');
  expect(steps(r.events)).not.toContain('execute');
  expect((await get(api, '/status')).stopped).toBe(true);
  expect((await post(api, '/tools/go_home')).ok).toBe(true); // a new request clears the stop
  api.stop();
});

it('rejects an empty message and resets the conversation', async () => {
  const api = new MockRobotPick({ delayScale: 0 });
  expect((await post(api, '/chat', { message: ' ' })).status).toBe(400);
  await post(api, '/chat', { message: 'what do you see?' });
  expect((await get(api, '/chat')).events.length).toBeGreaterThan(0);
  expect((await post(api, '/chat/reset')).ok).toBe(true);
  expect((await get(api, '/chat')).events).toEqual([]);
  api.stop();
});

it('reports the model, its load progress, the work area and each planned path', async () => {
  const api = new MockRobotPick({ delayScale: 0.3 });
  const first = await get(api, '/model/progress');
  expect(first.state).toBe('loading');
  expect(first.stages.map((s: { name: string }) => s.name)).toEqual(['arm', 'hand_eye', 'depth', 'detector', 'cameras', 'memory', 'self_mask']);
  while ((await get(api, '/model/progress')).state !== 'ready') await new Promise((resolve) => setTimeout(resolve, 20));
  const m = await get(api, '/model');
  expect(m).toMatchObject({ state: 'ready', percent: 100, detector: { loaded: true }, depth: { model: 'crestereo', loaded: true } });
  expect((await get(api, '/work-area')).work_area).toMatchObject({ shape: 'sphere', radius_m: 0.4 });
  expect((await get(api, '/motion/path')).current).toBeNull();
  await post(api, '/tools/go_home');
  const p = await get(api, '/motion/path');
  expect(p.current).toMatchObject({ label: 'home', status: 'reached', target: { position_m: [0.16, 0, 0.06] } });
  expect(p.current.tcp_path_m).toHaveLength(25);
  expect(p.current.tcp_path_m[0]).toEqual([0.12, 0, 0.08]);
  const plan = await post(api, '/tools/plan_grasp', { object_id: 1 });
  await post(api, '/tools/execute', { plan_id: plan.plan_id });
  const after = await get(api, '/motion/path');
  expect(after.current.label).toBe('lift');
  expect(after.recent.map((x: { label: string }) => x.label)).toEqual(['home', 'above it, to look again', 'pre-grasp, above it', 'down to grasp height']);
  api.stop();
});

it('lists the robot profiles and switches between them', async () => {
  const api = new MockRobotPick({ delayScale: 0 });
  const r = await get(api, '/robots');
  expect(r.active).toBe('elrobot-7v4');
  expect(r.robots.map((x: { name: string }) => x.name)).toEqual(['elrobot-12v', 'elrobot-7v4']);
  expect((await get(api, '/status')).arm_id).toBe('5B61037142');
  expect((await post(api, '/robot', { name: 'elrobot-12v' })).ok).toBe(true);
  expect((await get(api, '/status')).robot).toBe('elrobot-12v');
  expect((await post(api, '/robot', { name: 'nope' })).status).toBe(409);
  api.stop();
});
