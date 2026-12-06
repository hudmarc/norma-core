// For the mock backends only: Node cannot see the named exports of the CommonJS protobufjs runtime,
// so vite.config.ts points src/api/proto.js's `protobufjs/minimal` here when loading the mocks in Node.
// The browser app keeps importing protobufjs normally.

import { createRequire } from 'node:module';
import type * as Protobuf from 'protobufjs/minimal';

const protobuf = createRequire(import.meta.url)('protobufjs/minimal') as typeof Protobuf;

export const { Reader, Writer, util, roots } = protobuf;
export default protobuf;
