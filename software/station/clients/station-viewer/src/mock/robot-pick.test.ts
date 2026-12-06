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
