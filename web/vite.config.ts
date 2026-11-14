import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The built app is committed into the Python package and served by `tt serve`,
// so users of the tracker never need Node.
export default defineConfig({
  plugins: [react()],
  base: "./",
  build: {
    outDir: "../src/training_tracker/server/static",
    emptyOutDir: true,
    chunkSizeWarningLimit: 700,
  },
  server: {
    port: 5173,
    proxy: { "/api": { target: "http://127.0.0.1:8765", changeOrigin: false } },
  },
});
