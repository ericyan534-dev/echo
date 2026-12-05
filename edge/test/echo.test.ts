import { env } from "cloudflare:workers";
import { describe, expect, it } from "vitest";
import worker, { type Env } from "../src/index";

// Echo's real allow-list, as wrangler.jsonc sets it.
const ECHO_ALLOW = "GET /api/status, GET /api/config, POST /api/session, GET /ws";

let n = 0;
async function call(path: string, init: RequestInit = {}) {
  const headers = new Headers(init.headers);
  headers.set("cf-connecting-ip", `192.0.2.${(n += 1)}`);
  const request = new Request(`https://edge.test${path}`, { ...init, headers });
  return worker.fetch(request as Parameters<typeof worker.fetch>[0], { ...(env as unknown as Env), ALLOW: ECHO_ALLOW, MAX_BODY_BYTES: "4096" });
}

describe("Echo's allow-list", () => {
  it("keeps every other API path closed", async () => {
    for (const path of ["/api/audio/sources", "/api/anything"]) {
      expect((await call(path, { headers: { upgrade: "websocket", origin: "https://edge.test" } })).status).toBe(404);
    }
  });

  it("never proxies the server-side audio socket: it is just a page path", async () => {
    const r = await call("/ws/audio", { headers: { upgrade: "websocket", origin: "https://edge.test" } });
    expect(r.status).not.toBe(101);
    expect(r.headers.get("content-type")).toContain("text/html");
  });

  it("refuses a session request from another site", async () => {
    const r = await call("/api/session", { method: "POST", body: "{}", headers: { origin: "https://evil.example", "content-length": "2" } });
    expect(r.status).toBe(403);
  });

  it("refuses a WebSocket from another site and a GET on the session path", async () => {
    expect((await call("/ws", { headers: { upgrade: "websocket", origin: "https://evil.example" } })).status).toBe(403);
    expect((await call("/api/session")).status).toBe(405);
  });

  it("caps the session request body", async () => {
    const body = "x".repeat(5000);
    const r = await call("/api/session", { method: "POST", body, headers: { origin: "https://edge.test", "content-length": "5000" } });
    expect(r.status).toBe(413);
  });
});
