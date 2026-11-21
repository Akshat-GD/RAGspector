import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` serves the dashboard on :5173 and proxies /api to the FastAPI
// backend on :8000. `npm run build` writes the production bundle straight into
// the Python package, so `ragspector serve` can serve it without Node.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  build: { outDir: "../src/ragspector/api/static", emptyOutDir: true },
});
