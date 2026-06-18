import { defineConfig } from 'vite';
import { fileURLToPath } from 'url';

export default defineConfig({
  server: {
    port: 5173,
    host: true,
    cors: true,
    hmr: {
      port: 5173,
      host: 'localhost',
      protocol: 'ws'
    }
  },
  optimizeDeps: {
    include: ['three', 'socket.io-client'],
    exclude: ['react', 'react-dom', 'react-dom/client', 'react-router-dom', 'react/jsx-dev-runtime']
  },
  esbuild: {
    loader: 'jsx',
    include: /src\/.*\.jsx?$/,
    exclude: []
  },
  root: fileURLToPath(new URL('./', import.meta.url)),
  cacheDir: 'node_modules/.vite'
});
