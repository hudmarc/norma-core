import Long from 'long';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { normfs } from '@/api/proto.js';
import { MockStation } from './station';

// `npm run mock` is only useful while the real viewer can read what the mock Station serves.
// Drive the real WebSocketManager (NormFS client, frame parser) against it, in process.

let station: MockStation;

class MockStationSocket {
  static readonly OPEN = 1;
  static readonly CLOSED = 3;

  readyState = 0;
  binaryType: BinaryType = 'arraybuffer';
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent<ArrayBuffer>) => void | Promise<void>) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;

  constructor() {
    queueMicrotask(() => {
      this.readyState = MockStationSocket.OPEN;
      this.onopen?.();
    });
  }

  close() {
    this.readyState = MockStationSocket.CLOSED;
  }

  send(data: ArrayBuffer | Uint8Array) {
    const request = normfs.ClientRequest.decode(data instanceof Uint8Array ? data : new Uint8Array(data));
    for (const response of station.handle(request)) {
      const bytes = normfs.ServerResponse.encode(response).finish();
      queueMicrotask(() => void this.onmessage?.({ data: Uint8Array.from(bytes).buffer } as MessageEvent<ArrayBuffer>));
    }
  }
}

beforeEach(() => {
  vi.resetModules();
  station = new MockStation();
  vi.stubGlobal('WebSocket', MockStationSocket);
  vi.stubGlobal('window', {
    location: { host: 'mock.test' },
    stationDesktop: undefined,
    setInterval,
    clearInterval,
    setTimeout,
    clearTimeout,
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

it('serves live and history frames the viewer decodes into an SO-101 bus, sysinfo and Victron', async () => {
  const { default: manager } = await import('@/api/websocket');
  station.tick();

  await vi.waitFor(() => expect(manager.getLiveSnapshot().frame).not.toBeNull(), { timeout: 2000 });
  const live = manager.getLiveSnapshot().frame!;
  const bus = live.st3215?.data.buses?.[0];
  expect(bus?.motors).toHaveLength(6);
  expect(bus?.motors?.every((m) => m.state?.length && m.rangeFreezed)).toBe(true);
  expect(live.sysinfo?.data.data?.hostname).toBe('mock-station');
  expect(live.victronSmartSolar?.[0]?.data.data?.length).toBeGreaterThan(0);

  // History starts at entry 0 (useTimelineState) and points at the slow queues' older entries.
  const first = await manager.getFrame(new Uint8Array(Long.ZERO.toBytesLE()));
  expect(first.st3215?.data.buses?.[0]?.motors).toHaveLength(6);
  expect(first.sysinfo?.data.data?.hostname).toBe('mock-station');
});
