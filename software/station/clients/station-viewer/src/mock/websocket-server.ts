// Just enough of RFC 6455 for the mock Station: binary messages, ping/pong and close.
// Dev-only (`npm run mock`); the app never imports this file.

import { createHash } from 'node:crypto';
import type { IncomingMessage } from 'node:http';
import type { Duplex } from 'node:stream';

const HANDSHAKE_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';

const OP_CONTINUATION = 0x0;
const OP_BINARY = 0x2;
const OP_CLOSE = 0x8;
const OP_PING = 0x9;
const OP_PONG = 0xa;

export interface MockWebSocket {
  send(data: Uint8Array): void;
  close(): void;
  readonly isOpen: boolean;
  onMessage: ((data: Uint8Array) => void) | null;
  onClose: (() => void) | null;
}

function frame(opcode: number, payload: Uint8Array): Buffer {
  const length = payload.length;
  let header: Buffer;
  if (length < 126) {
    header = Buffer.from([0x80 | opcode, length]);
  } else if (length < 0x10000) {
    header = Buffer.alloc(4);
    header[0] = 0x80 | opcode;
    header[1] = 126;
    header.writeUInt16BE(length, 2);
  } else {
    header = Buffer.alloc(10);
    header[0] = 0x80 | opcode;
    header[1] = 127;
    header.writeBigUInt64BE(BigInt(length), 2);
  }
  return Buffer.concat([header, payload]);
}

/** Completes the handshake of an HTTP upgrade request and returns the open socket. */
export function acceptWebSocket(req: IncomingMessage, socket: Duplex): MockWebSocket | null {
  const key = req.headers['sec-websocket-key'];
  if (typeof key !== 'string') {
    socket.end('HTTP/1.1 400 Bad Request\r\n\r\n');
    return null;
  }
  const accept = createHash('sha1').update(key + HANDSHAKE_GUID).digest('base64');
  socket.write(
    'HTTP/1.1 101 Switching Protocols\r\n'
      + 'Upgrade: websocket\r\n'
      + 'Connection: Upgrade\r\n'
      + `Sec-WebSocket-Accept: ${accept}\r\n\r\n`,
  );

  let open = true;
  let pending: Buffer = Buffer.alloc(0);
  let fragments: Buffer[] = [];

  const ws: MockWebSocket = {
    get isOpen() {
      return open;
    },
    onMessage: null,
    onClose: null,
    send(data) {
      if (open) socket.write(frame(OP_BINARY, data));
    },
    close() {
      if (!open) return;
      socket.write(frame(OP_CLOSE, new Uint8Array()));
      socket.end();
      finish();
    },
  };

  const finish = () => {
    if (!open) return;
    open = false;
    ws.onClose?.();
  };

  const readFrames = () => {
    for (;;) {
      if (pending.length < 2) return;
      const fin = (pending[0] & 0x80) !== 0;
      const opcode = pending[0] & 0x0f;
      const masked = (pending[1] & 0x80) !== 0;
      let length = pending[1] & 0x7f;
      let offset = 2;
      if (length === 126) {
        if (pending.length < 4) return;
        length = pending.readUInt16BE(2);
        offset = 4;
      } else if (length === 127) {
        if (pending.length < 10) return;
        length = Number(pending.readBigUInt64BE(2));
        offset = 10;
      }
      const maskOffset = offset;
      if (masked) offset += 4;
      if (pending.length < offset + length) return;

      const payload = Buffer.from(pending.subarray(offset, offset + length));
      if (masked) {
        for (let i = 0; i < payload.length; i++) payload[i] ^= pending[maskOffset + (i % 4)];
      }
      pending = pending.subarray(offset + length);

      if (opcode === OP_CLOSE) {
        ws.close();
        return;
      }
      if (opcode === OP_PING) {
        socket.write(frame(OP_PONG, payload));
        continue;
      }
      if (opcode === OP_PONG) continue;
      if (opcode !== OP_CONTINUATION) fragments = [];
      fragments.push(payload);
      if (fin) {
        const message = new Uint8Array(Buffer.concat(fragments));
        fragments = [];
        ws.onMessage?.(message);
      }
    }
  };

  socket.on('data', (chunk: Buffer) => {
    pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
    readFrames();
  });
  socket.on('close', finish);
  socket.on('error', finish);

  return ws;
}
