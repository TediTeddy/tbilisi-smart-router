import { defineConfig } from 'vite';

// Relative paths, so the build works at https://<user>.github.io/tbilisi-smart-router/ or anywhere else.
export default defineConfig({
  base: './',
  build: { target: 'es2022', chunkSizeWarningLimit: 1000 },
});
