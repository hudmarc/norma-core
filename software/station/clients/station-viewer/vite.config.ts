import { execSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import viteCompression from 'vite-plugin-compression';

const workspaceCargoTomlPath = path.resolve(__dirname, '../../../../Cargo.toml');

function resolveWorkspaceVersion(): string {
  try {
    const cargoToml = readFileSync(workspaceCargoTomlPath, 'utf8');
    const lines = cargoToml.split(/\r?\n/);
    let inWorkspacePackage = false;

    for (const line of lines) {
      const trimmedLine = line.trim();

      if (!trimmedLine || trimmedLine.startsWith('#')) {
        continue;
      }

      if (trimmedLine.startsWith('[') && trimmedLine.endsWith(']')) {
        inWorkspacePackage = trimmedLine === '[workspace.package]';
        continue;
      }

      if (!inWorkspacePackage) {
        continue;
      }

      const versionMatch = trimmedLine.match(/^version\s*=\s*"([^"]+)"/);
      if (versionMatch) {
        return versionMatch[1];
      }
    }
  } catch {
    return 'unknown';
  }

  return 'unknown';
}

function resolveGitHash(): string {
  try {
    return execSync('git rev-parse --short=7 HEAD', { stdio: ['ignore', 'pipe', 'ignore'] })
      .toString()
      .trim();
  } catch {
    return 'unknown';
  }
}

const stationVersion = `${resolveWorkspaceVersion()} (${resolveGitHash()})`;

// `npm run mock` (vite --mode mock): the dev server starts a simulated Station and robot-pick API
// (src/mock/) and proxies /api to the mock Station. Other modes are unaffected.
const MOCK_STATION_PORT = Number(process.env.MOCK_STATION_PORT ?? 18889);
const MOCK_ROBOT_PICK_PORT = Number(process.env.MOCK_ROBOT_PICK_PORT ?? 8030); // RobotPickPage's default API

function mockBackends(): Plugin {
  return {
    name: 'station-viewer-mock-backends',
    apply: 'serve',
    enforce: 'pre',
    // The mocks run in Node (SSR loader), where protobufjs's CommonJS named exports are not
    // visible to src/api/proto.js; give that loader an ES module shim. The browser is untouched.
    config: () => ({ ssr: { noExternal: ['protobufjs'] } }),
    resolveId(id, _importer, options) {
      if (options.ssr && id === 'protobufjs/minimal') {
        return path.resolve(__dirname, 'src/mock/protobufjs-minimal.ts');
      }
      return null;
    },
    async configureServer(server) {
      const { startMockBackends } = await server.ssrLoadModule('/src/mock/server.ts');
      const stop: () => void = await startMockBackends({
        stationPort: MOCK_STATION_PORT,
        robotPickPort: MOCK_ROBOT_PICK_PORT,
      });
      server.httpServer?.once('close', stop);
    },
  };
}

// https://vite.dev/config/
export default defineConfig(({ mode }) => ({
  // Required for loading the built viewer from Electron via file://.
  base: './',
  worker: { format: 'es' },
  define: {
    __STATION_VERSION__: JSON.stringify(stationVersion),
  },
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  assetsInclude: ['**/*.urdf', '**/*.stl'],
  esbuild: {
    supported: {
      'top-level-await': true, // browsers can handle top-level-await features
    },
  },
  server: {
    host: '::',
    allowedHosts: ['localhost', 'ds-pc.server'],
    port: 5173,
    proxy: {
      '/api': {
        target: mode === 'mock' ? `ws://127.0.0.1:${MOCK_STATION_PORT}` : 'ws://localhost:8889',
        changeOrigin: false,
        ws: true,
      },
    },
  },
  plugins: [
    viteCompression({
      algorithm: 'gzip',
      ext: '.gz',
      threshold: 1024,
      filter: /\.(js|mjs|json|css|html|urdf|stl|wasm)$/i,
    }),
    react(),
    tailwindcss(),
    mode === 'mock' && mockBackends(),
  ],
}));
