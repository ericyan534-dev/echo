import { cloudflareTest } from "@cloudflare/vitest-plugin";
import { defineConfig } from "vitest/config";

export const BACKEND_PORT = 4501;

export default defineConfig({
  plugins: [
    cloudflareTest({
      wrangler: { configPath: "./wrangler.jsonc" },
      miniflare: {
        // The guard's own tests exercise the template's demo paths; echo.test.ts
        // checks Echo's real allow-list from wrangler.jsonc.
        bindings: {
          EDGE_SECRET: "test-secret",
          BACKEND_ORIGIN: `http://127.0.0.1:${BACKEND_PORT}`,
          ALLOW: "GET /api/status, GET /api/headers, POST /api/echo, GET /api/sse, GET /ws/echo",
          MAX_BODY_BYTES: "65536",
          DAILY_BUDGET: "300",
        },
      },
    }),
  ],
  test: { globalSetup: ["./test/fake-backend.ts"] },
});
