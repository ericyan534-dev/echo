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

describe("the app's files", () => {
  it("serves a real robots.txt as plain text", async () => {
    const r = await call("/robots.txt");
    expect(r.status).toBe(200);
    expect(r.headers.get("content-type")).toContain("text/plain");
    expect(await r.text()).toContain("User-agent: *");
  });

  it("answers 404, never the page, for a missing file", async () => {
    for (const path of ["/assets/nope-123.js", "/assets/old-build.css", "/sitemap.xml", "/favicon.ico", "/nope.png", "/assets/whatever"]) {
      const r = await call(path);
      expect(r.status, path).toBe(404);
      expect(r.headers.get("content-type"), path).not.toContain("text/html");
    }
  });

  it("gives every app route the page with its charset, open to the analytics beacon (no no-transform)", async () => {
    for (const path of ["/", "/listen", "/phrases", "/words", "/history", "/settings", "/how", "/some/other/route"]) {
      const r = await call(path);
      expect(r.status, path).toBe(200);
      expect(r.headers.get("content-type"), path).toBe("text/html; charset=utf-8");
      expect(r.headers.get("cache-control"), path).not.toContain("no-transform");
      expect(await r.text(), path).toContain('<div id="app">');
    }
  });

  it("still serves files that exist with their own types", async () => {
    const r = await call("/icon.svg");
    expect(r.status).toBe(200);
    expect(r.headers.get("content-type")).toContain("image/svg+xml");
  });
});
