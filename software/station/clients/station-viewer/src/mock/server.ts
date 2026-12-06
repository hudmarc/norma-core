// Starts the mock Station and the mock robot-pick API for `npm run mock` (vite --mode mock).
// vite.config.ts loads this through the dev server only in mock mode; the app never imports it.

import { createServer, type Server } from 'node:http';
import { normfs } from '@/api/proto.js';
import { MockRobotPick } from './robot-pick';
import { MockStation, TICK_HZ } from './station';
import { acceptWebSocket } from './websocket-server';

export interface MockBackendsOptions {
  stationPort: number;
  robotPickPort: number;
}

const LOCAL_ORIGIN = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/;

function listen(server: Server, port: number, host: string, name: string): Promise<boolean> {
  return new Promise((resolve) => {
    server.once('error', (err: NodeJS.ErrnoException) => {
      console.warn(`[mock] ${name} not started on ${host}:${port}: ${err.code === 'EADDRINUSE' ? 'port in use' : err.message}`);
      resolve(false);
    });
    server.listen(port, host, () => resolve(true));
  });
}

function startStation(port: number): Promise<() => void> {
  const station = new MockStation();
  const timer = setInterval(() => station.tick(), 1000 / TICK_HZ);

  const server = createServer((_req, res) => {
    res.writeHead(426, { 'content-type': 'text/plain' }).end('mock Station: WebSocket only\n');
  });
  server.on('upgrade', (req, socket) => {
    const ws = acceptWebSocket(req, socket);
    if (!ws) return;
    ws.onMessage = (data) => {
      let request: normfs.ClientRequest;
      try {
        request = normfs.ClientRequest.decode(data);
      } catch (err) {
        console.warn('[mock] station: undecodable request', err);
        return;
      }
      for (const response of station.handle(request)) {
        ws.send(normfs.ServerResponse.encode(response).finish());
      }
    };
  });

  return listen(server, port, '127.0.0.1', 'Station').then((ok) => {
    if (ok) console.log(`[mock] Station (NormFS over WebSocket) on ws://127.0.0.1:${port}/api`);
    return () => {
      clearInterval(timer);
      server.close();
      server.closeAllConnections();
    };
  });
}

function startRobotPick(port: number): Promise<() => void> {
  const api = new MockRobotPick();
  const server = createServer((req, res) => {
    const origin = req.headers.origin;
    const cors: Record<string, string> = origin && LOCAL_ORIGIN.test(origin)
      ? { 'access-control-allow-origin': origin, vary: 'origin' }
      : {};
    if (origin && !LOCAL_ORIGIN.test(origin)) {
      res.writeHead(403, { 'content-type': 'application/json' }).end(JSON.stringify({ ok: false, error: `origin ${origin} not allowed` }));
      return;
    }
    if (req.method === 'OPTIONS') {
      res.writeHead(204, {
        ...cors,
        'access-control-allow-methods': 'GET, POST, OPTIONS',
        'access-control-allow-headers': 'content-type',
        'access-control-max-age': '600',
      }).end();
      return;
    }
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => {
      void api.handle(req.method ?? 'GET', req.url ?? '/', Buffer.concat(chunks).toString('utf8')).then((r) => {
        res.writeHead(r.status, { ...cors, 'content-type': r.contentType, 'cache-control': 'no-store' }).end(r.body);
      });
    });
  });

  return listen(server, port, '127.0.0.1', 'robot-pick API').then((ok) => {
    if (ok) console.log(`[mock] robot-pick API on http://127.0.0.1:${port}`);
    return () => {
      api.stop();
      server.close();
      server.closeAllConnections();
    };
  });
}

/** Starts both mock backends; resolves to a function that stops them. */
export async function startMockBackends({ stationPort, robotPickPort }: MockBackendsOptions): Promise<() => void> {
  const stops = await Promise.all([startStation(stationPort), startRobotPick(robotPickPort)]);
  return () => stops.forEach((stop) => stop());
}
