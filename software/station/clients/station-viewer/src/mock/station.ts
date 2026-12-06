// A simulated Station for `npm run mock`: an in-memory NormFS that answers the viewer's requests,
// filled at 20 Hz by simulated devices. Dev-only; the app never imports this file.
//
// The device payloads are built the way the viewer's tests build them:
//   ST3215 motor registers   src/st3215/robot-rendering/arm-state.test.ts, src/hooks/useBusRole.test.ts
//   sysinfo envelope         src/api/websocket.test.ts (createSysinfoData)
//   Victron VE.Direct text   src/devices/vesc-pwm-output-control/rover-power.test.ts
//   NormFS read responses    src/api/websocket.test.ts (FakeWebSocket)

import Long from 'long';
import {
  drivers,
  inference,
  normfs,
  st3215,
  startups,
  sysinfo,
  victron_smartsolar_mppt as victron,
} from '@/api/proto.js';

export const TICK_HZ = 20;
const BACKLOG_SECONDS = 60;
const MAX_ENTRIES_PER_QUEUE = TICK_HZ * 60 * 30; // 30 minutes of live frames
const SLOW_EVERY_TICKS = TICK_HZ; // sysinfo and Victron publish once a second

export const QUEUES = {
  inference: 'inference-states',
  startups: 'startups',
  tags: 'inference-tags/rx',
  commands: 'commands',
  st3215: 'mock/st3215/inference',
  sysinfo: 'mock/sysinfo',
  victron: 'mock/victron-smartsolar-mppt/rx',
} as const;

// ST3215 register addresses (src/st3215/motor-parser.ts).
const ADDR_TORQUE_ENABLE = 0x28;
const ADDR_GOAL_POSITION = 0x2a;
const ADDR_PRESENT_POSITION = 0x38;
const ADDR_PRESENT_VELOCITY = 0x3a;
const ADDR_PRESENT_VOLTAGE = 0x3e;
const ADDR_PRESENT_TEMPERATURE = 0x3f;
const ADDR_PRESENT_CURRENT = 0x45;
const MOTOR_STATE_SIZE = 0x47;

const MOTOR_COUNT = 6; // SO-101 follower (src/devices/so101/config.ts)
const RANGE_MIN = 1000;
const RANGE_MAX = 3000;
const FOLLOWER_DECIVOLTS = 120; // at or above LEADER_MAX_VOLTAGE_DECIVOLTS (src/st3215/bus-role.ts)

export interface MockClock {
  monotonicNs(): number;
  wallNs(): number;
}

const performanceClock: MockClock = {
  // Offset so stamps from the pre-filled backlog stay positive.
  monotonicNs: () => Math.round((performance.now() + (BACKLOG_SECONDS + 3600) * 1000) * 1e6),
  wallNs: () => Date.now() * 1e6,
};

function idBytes(id: number): Uint8Array {
  return new Uint8Array(Long.fromNumber(id, true).toBytesLE());
}

function idFromBytes(raw: Uint8Array | null | undefined): number {
  const bytes = Array.from(raw ?? []);
  while (bytes.length < 8) bytes.push(0);
  return Long.fromBytesLE(bytes.slice(0, 8), true).toNumber();
}

function toNumber(value: number | Long | null | undefined): number {
  if (value == null) return 0;
  return typeof value === 'number' ? value : Long.fromValue(value).toNumber();
}

class MemoryQueue {
  firstId = 0;
  readonly entries: Uint8Array[] = [];

  get lastId(): number {
    return this.firstId + this.entries.length - 1;
  }

  append(data: Uint8Array): number {
    this.entries.push(data);
    if (this.entries.length > MAX_ENTRIES_PER_QUEUE + 1000) {
      this.entries.splice(0, 1000);
      this.firstId += 1000;
    }
    return this.lastId;
  }

  get(id: number): Uint8Array | undefined {
    return this.entries[id - this.firstId];
  }
}

export function motorState(position: number, velocity: number, temperature: number, current: number): Uint8Array {
  const state = new Uint8Array(MOTOR_STATE_SIZE);
  const put16 = (addr: number, value: number) => {
    state[addr] = value & 0xff;
    state[addr + 1] = (value >> 8) & 0xff;
  };
  state[ADDR_TORQUE_ENABLE] = 1;
  put16(ADDR_GOAL_POSITION, position);
  put16(ADDR_PRESENT_POSITION, position);
  // ST3215 registers are sign-magnitude with bit 15 as the sign.
  put16(ADDR_PRESENT_VELOCITY, velocity < 0 ? 0x8000 | -velocity : velocity);
  state[ADDR_PRESENT_VOLTAGE] = FOLLOWER_DECIVOLTS;
  state[ADDR_PRESENT_TEMPERATURE] = temperature;
  put16(ADDR_PRESENT_CURRENT, current);
  return state;
}

function victronTextBlock(t: number): Uint8Array {
  const sun = Math.max(0, Math.sin(t / 30));
  const panelPowerW = Math.round(40 * sun);
  const batteryCurrentMa = Math.round(panelPowerW * 70 - 900);
  const lines = [
    ['V', '13270'],
    ['I', String(batteryCurrentMa)],
    ['VPV', String(Math.round(18000 + 2000 * sun))],
    ['PPV', String(panelPowerW)],
    ['IL', '900'],
    ['LOAD', 'ON'],
    ['CS', panelPowerW > 0 ? '3' : '0'],
    ['MPPT', panelPowerW > 0 ? '2' : '0'],
    ['ERR', '0'],
    ['OR', '0x00000000'],
    ['H19', '1234'],
    ['H20', '12'],
    ['H21', '45'],
    ['H22', '15'],
    ['H23', '48'],
  ];
  return new TextEncoder().encode(lines.map(([k, v]) => `${k}\t${v}\r\n`).join(''));
}

export class MockStation {
  private readonly queues = new Map<string, MemoryQueue>();
  private readonly appStartId = Long.fromNumber(Math.floor(Math.random() * 2 ** 32), true);
  private tickCount = 0;

  constructor(private readonly clock: MockClock = performanceClock) {
    for (const name of Object.values(QUEUES)) this.queues.set(name, new MemoryQueue());
    this.fillBacklog();
  }

  /** Publishes one round of device data and the inference-states entry pointing at it. */
  tick(nowMonotonicNs = this.clock.monotonicNs(), nowWallNs = this.clock.wallNs()): void {
    const t = nowMonotonicNs / 1e9;
    const stamps = {
      monotonicStampNs: Long.fromNumber(nowMonotonicNs, true),
      localStampNs: Long.fromNumber(nowWallNs, true),
      appStartId: this.appStartId,
    };
    const Q = drivers.QueueDataType;
    const entries: inference.InferenceRx.IEntry[] = [];
    const publish = (queue: string, type: drivers.QueueDataType, data: Uint8Array | null) => {
      const q = this.queues.get(queue)!;
      const id = data ? q.append(data) : q.lastId;
      if (id >= q.firstId) entries.push({ queue, type, ptr: idBytes(id) });
    };

    publish(QUEUES.st3215, Q.QDT_ST3215_INFERENCE, st3215.InferenceState.encode(this.st3215State(t, stamps)).finish());

    const slow = this.tickCount % SLOW_EVERY_TICKS === 0;
    publish(QUEUES.sysinfo, Q.QDT_SYSTEM, slow ? sysinfo.Envelope.encode(this.sysinfo(t, stamps)).finish() : null);
    publish(
      QUEUES.victron,
      Q.QDT_VICTRON_SMARTSOLAR_MPPT_RX,
      slow
        ? victron.RxEnvelope.encode({
          ...stamps,
          signalType: victron.VictronSignalType.VICTRON_TEXT_BLOCK,
          device: { portName: '/dev/ttyMOCK1', productId: 0xa053, modelName: 'SmartSolar MPPT 75/15 (mock)' },
          data: victronTextBlock(t),
        }).finish()
        : null,
    );

    this.queues.get(QUEUES.inference)!.append(inference.InferenceRx.encode({ ...stamps, entries }).finish());
    this.tickCount += 1;
  }

  /** Answers one client request; an empty list means no reply (as for an unknown request). */
  handle(request: normfs.IClientRequest): normfs.IServerResponse[] {
    if (request.setup) {
      return [{ setup: { version: request.setup.version ?? Long.UONE, instanceId: 'mock-station' } }];
    }
    if (request.ping) {
      return [{
        ping: {
          request: request.ping,
          localStampNs: Long.fromNumber(this.clock.wallNs(), true),
          monotonicStampNs: Long.fromNumber(this.clock.monotonicNs(), true),
        },
      }];
    }
    if (request.write) {
      const queue = this.queueFor(request.write.queueId ?? '');
      const ids = (request.write.packets ?? []).map((packet) => ({ raw: idBytes(queue.append(packet)) }));
      return [{ write: { writeId: request.write.writeId, result: normfs.WriteResponse.Result.WR_DONE, ids } }];
    }
    if (request.read) return this.read(request.read);
    return [];
  }

  private read(read: normfs.IReadRequest): normfs.IServerResponse[] {
    const R = normfs.ReadResponse.Result;
    const readId = read.readId;
    const reply = (result: normfs.ReadResponse.Result, extra: Partial<normfs.IReadResponse> = {}) => ({
      read: { readId, result, ...extra },
    });

    const queue = this.queues.get(read.queueId ?? '');
    if (!queue) return [reply(R.RR_QUEUE_NOT_FOUND)];
    if (queue.entries.length === 0) return [reply(R.RR_START), reply(R.RR_END)];

    const offset = idFromBytes(read.offset?.id?.raw);
    let start: number;
    if (read.offset?.type === normfs.OffsetType.OT_SHIFT_FROM_TAIL) {
      start = Math.max(queue.firstId, queue.lastId - offset);
    } else {
      start = offset;
      if (start < queue.firstId || start > queue.lastId) return [reply(R.RR_NOT_FOUND)];
    }

    const step = Math.max(1, toNumber(read.step));
    const limit = toNumber(read.limit) || Infinity; // 0 = everything there is (the real server keeps following)
    const out: normfs.IServerResponse[] = [reply(R.RR_START)];
    for (let id = start, n = 0; id <= queue.lastId && n < limit; id += step, n++) {
      out.push(reply(R.RR_ENTRY, {
        id: { raw: idBytes(id) },
        data: queue.get(id),
        dataSource: normfs.ReadResponse.DataSource.DS_MEMORY,
        encoding: normfs.Encoding.ENC_NONE,
      }));
    }
    out.push(reply(R.RR_END));
    return out;
  }

  private queueFor(name: string): MemoryQueue {
    let queue = this.queues.get(name);
    if (!queue) {
      queue = new MemoryQueue();
      this.queues.set(name, queue);
    }
    return queue;
  }

  /** A minute of history before "now", so the History page has something to scrub. */
  private fillBacklog(): void {
    const now = this.clock.monotonicNs();
    const wall = this.clock.wallNs();
    const ticks = BACKLOG_SECONDS * TICK_HZ;
    const stepNs = 1e9 / TICK_HZ;
    this.queues.get(QUEUES.startups)!.append(startups.StationStartup.encode({
      monotonicStampNs: Long.fromNumber(now - ticks * stepNs, true),
      localStampNs: Long.fromNumber(wall - ticks * stepNs, true),
      appStartId: this.appStartId,
      version: 'mock',
      gitHash: 'mock',
      inferenceQueuePtr: idBytes(0),
    }).finish());
    for (let i = ticks; i > 0; i--) this.tick(now - i * stepNs, wall - i * stepNs);
  }

  private st3215State(
    t: number,
    stamps: { monotonicStampNs: Long; localStampNs: Long; appStartId: Long },
  ): st3215.IInferenceState {
    const mid = (RANGE_MIN + RANGE_MAX) / 2;
    const amplitude = (RANGE_MAX - RANGE_MIN) * 0.35;
    const motors = Array.from({ length: MOTOR_COUNT }, (_, i): st3215.InferenceState.IMotorState => {
      const phase = t * (0.4 + i * 0.07) + i;
      const position = Math.round(mid + amplitude * Math.sin(phase));
      const velocity = Math.round(amplitude * (0.4 + i * 0.07) * Math.cos(phase) / 10);
      return {
        id: i + 1,
        monotonicStampNs: stamps.monotonicStampNs,
        systemStampNs: stamps.localStampNs,
        appStartId: stamps.appStartId,
        state: motorState(position, velocity, 33 + i, 20 + Math.abs(velocity) % 40),
        rangeMin: RANGE_MIN,
        rangeMax: RANGE_MAX,
        rangeFreezed: true,
      };
    });
    return {
      buses: [{
        bus: {
          portName: '/dev/ttyMOCK0',
          serialNumber: 'MOCK-SO101',
          manufacturer: 'NormaCore (mock)',
          product: 'SO-101 follower (mock)',
          portBaudRate: 1_000_000,
        },
        monotonicStampNs: stamps.monotonicStampNs,
        systemStampNs: stamps.localStampNs,
        appStartId: stamps.appStartId,
        motors,
      }],
    };
  }

  private sysinfo(
    t: number,
    stamps: { monotonicStampNs: Long; localStampNs: Long; appStartId: Long },
  ): sysinfo.IEnvelope {
    const gib = 1024 ** 3;
    return {
      ...stamps,
      data: {
        hostname: 'mock-station',
        name: 'Mock Station',
        cpuArch: 'x86_64',
        physicalCoreCount: Long.fromNumber(4, true),
        os: { name: 'Linux', release: 'mock', kernelVersion: '6.0.0-mock' },
        memory: {
          totalBytes: Long.fromNumber(8 * gib, true),
          usedBytes: Long.fromNumber(Math.round((3 + Math.sin(t / 10)) * gib), true),
        },
        cpu: Array.from({ length: 4 }, (_, i) => ({
          name: `cpu${i}`,
          brand: 'Mock CPU',
          frequency: Long.fromNumber(2400, true),
          usage: 20 + 15 * Math.sin(t / 5 + i),
        })),
      },
    };
  }
}
