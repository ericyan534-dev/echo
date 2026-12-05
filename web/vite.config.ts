import preact from "@preact/preset-vite";
import { defineConfig } from "vitest/config";

const backend = process.env.ECHO_BACKEND ?? "http://127.0.0.1:4530";

export default defineConfig({
  plugins: [preact()],
  build: { target: "es2022", assetsInlineLimit: 0 },
  server: {
    proxy: {
      "/api": backend,
      "/ws": { target: backend.replace(/^http/, "ws"), ws: true },
    },
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
    testTimeout: 60000,
  },
});
