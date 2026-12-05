import { env } from "cloudflare:workers";
import { afterEach, describe, expect, it, vi } from "vitest";
import worker, { clientKey, type Env } from "../src/index";

let counter = 0;
/** A fresh address per call keeps the per-address limiter from coupling tests together. */
const freshIp = () => `198.51.100.${(counter += 1)}`;

async function call(path: string, init: RequestInit = {}, overrides: Partial<Env> = {}, ip = freshIp()) {
  const headers = new Headers(init.headers);
  headers.set("cf-connecting-ip", ip);
  const request = new Request(`https://edge.test${path}`, { ...init, headers });
  return worker.fetch(request as Parameters<typeof worker.fetch>[0], { ...(env as unknown as Env), ...overrides });
}

const post = (path: string, body: BodyInit = "{}", headers: Record<string, string> = {}, overrides: Partial<Env> = {}) =>
  
  // A real incoming request always carries Content-Length; a constructed one does not, so it is set here.
  call(path, { method: "POST", body, headers: { origin: "https://edge.test", "content-length": String(new TextEncoder().encode(String(body)).length), ...headers } }, overrides);

afterEach(() => vi.useRealTimers());

describe("kill switch", () => {
  it("answers 503 JSON before anything else, status included", async () => {
    for (const path of ["/api/status", "/api/headers", "/nothing/here"]) {
      const response = await call(path.startsWith("/api") ? path : "/api/x", {}, { KILL_SWITCH: "1" });
      expect(response.status).toBe(503);
      expect(await response.json()).toEqual({ error: "demo_off" });
    }
  });
});

describe("method and path allow-list", () => {
  it("refuses an unknown path with 404", async () => {
    const response = await call("/api/secret-admin");
    expect(response.status).toBe(404);
    expect(await response.json()).toEqual({ error: "not_found" });
  });

  it("refuses a known path with the wrong method and names the allowed ones", async () => {
    const response = await post("/api/headers");
    expect(response.status).toBe(405);
    expect(response.headers.get("allow")).toBe("GET");
  });

  it("matches prefix rules ending in *", async () => {
    const response = await call("/api/v2/deep/path", {}, { ALLOW: "GET /api/v2/*" });
    expect(response.status).toBe(404); // allowed by the list, and the fake backend has no such route
  });

  it("serves HEAD wherever GET is allowed", async () => {
    expect((await call("/api/headers", { method: "HEAD" })).status).toBe(200);
  });

  it("lets non-API paths fall through to the static assets", async () => {
    const response = await call("/index.html");
    expect(response.status).toBe(200);
    expect(await response.text()).toContain("Echo: a word-finding aid built for aphasia");
  });
});

describe("origin check", () => {
  it("refuses a POST with no Origin", async () => {
    const response = await call("/api/echo", { method: "POST", body: "x" });
    expect(response.status).toBe(403);
    expect(await response.json()).toEqual({ error: "bad_origin" });
  });

  it("refuses a POST from another host, including look-alikes", async () => {
    for (const origin of ["https://evil.example", "https://edge.test.evil.example", "null", "not a url"]) {
      expect((await post("/api/echo", "x", { origin })).status).toBe(403);
    }
  });

  it("accepts a POST from the same host", async () => {
    expect((await post("/api/echo", "x")).status).toBe(200);
  });

  it("does not require Origin on a plain GET", async () => {
    expect((await call("/api/headers")).status).toBe(200);
  });

  it("applies to WebSocket upgrades from another host", async () => {
    const response = await call("/ws/echo", { headers: { upgrade: "websocket", origin: "https://evil.example" } });
    expect(response.status).toBe(403);
  });
});

describe("rate limit", () => {
  it("refuses an address after its allowance and leaves other addresses alone", async () => {
    const ip = "203.0.113.50";
    const statuses: number[] = [];
    for (let i = 0; i < 31; i++) statuses.push((await call("/api/headers", {}, {}, ip)).status);
    expect(statuses.slice(0, 30).every((status) => status === 200)).toBe(true);
    expect(statuses[30]).toBe(429);
    expect((await call("/api/headers", {}, {}, ip)).headers.get("retry-after")).toBe("10");
    expect((await call("/api/headers")).status).toBe(200);
  });

  it("keys IPv6 addresses by their /64", () => {
    expect(clientKey("2001:db8:1:2:aaaa:bbbb:cccc:dddd")).toBe("2001:db8:1:2");
    expect(clientKey("2001:db8::1")).toBe("2001:db8:0:0");
    expect(clientKey("::1")).toBe("0:0:0:0");
    expect(clientKey("203.0.113.9")).toBe("203.0.113.9");
    expect(clientKey(null)).toBe("unknown");
  });
});

describe("body size cap", () => {
  it("refuses a declared body over the cap with 413", async () => {
    const response = await post("/api/echo", "x".repeat(101), {}, { MAX_BODY_BYTES: "100" });
    expect(response.status).toBe(413);
    expect(await response.json()).toEqual({ error: "body_too_large" });
  });

  it("accepts a body exactly at the cap", async () => {
    expect((await post("/api/echo", "x".repeat(100), {}, { MAX_BODY_BYTES: "100" })).status).toBe(200);
  });

  it("refuses a body of unknown length with 411", async () => {
    const stream = new ReadableStream({ start: (controller) => (controller.enqueue(new TextEncoder().encode("x")), controller.close()) });
    const response = await call("/api/echo", { method: "POST", body: stream, headers: { origin: "https://edge.test" }, duplex: "half" } as RequestInit);
    expect(response.status).toBe(411);
  });

  it("does not spend budget on a refused body", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2031-03-01T10:00:00Z"));
    const overrides = { DAILY_BUDGET: "1", MAX_BODY_BYTES: "10" };
    expect((await post("/api/echo", "x".repeat(11), {}, overrides)).status).toBe(413);
    expect((await post("/api/echo", "ok", {}, overrides)).status).toBe(200);
  });
});

describe("daily budget", () => {
  it("answers 429 demo_budget_reached once used up and starts again at 00:00 UTC", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    const overrides = { DAILY_BUDGET: "2" };
    vi.setSystemTime(new Date("2030-01-01T23:59:00Z"));
    expect((await call("/api/headers", {}, overrides)).status).toBe(200);
    expect((await call("/api/headers", {}, overrides)).status).toBe(200);
    const refused = await call("/api/headers", {}, overrides);
    expect(refused.status).toBe(429);
    expect(await refused.json()).toEqual({ error: "demo_budget_reached" });

    vi.setSystemTime(new Date("2030-01-02T00:00:01Z"));
    expect((await call("/api/headers", {}, overrides)).status).toBe(200);
  });

  it("never counts status checks, and still answers them when the budget is gone", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2030-02-01T12:00:00Z"));
    const overrides = { DAILY_BUDGET: "0" };
    expect((await call("/api/headers", {}, overrides)).status).toBe(429);
    expect((await call("/api/status", {}, overrides)).status).toBe(200);
  });

  it("counts atomically under concurrent requests", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2030-03-01T12:00:00Z"));
    const results = await Promise.all(Array.from({ length: 12 }, () => call("/api/headers", {}, { DAILY_BUDGET: "5" })));
    expect(results.filter((response) => response.status === 200)).toHaveLength(5);
    expect(results.filter((response) => response.status === 429)).toHaveLength(7);
  });
});

describe("proxy", () => {
  it("adds the edge secret and the real client address, and ignores spoofed values", async () => {
    const response = await call("/api/headers", { headers: { "x-edge-secret": "forged", "x-client-ip": "6.6.6.6", cookie: "a=b" } }, {}, "203.0.113.7");
    const seen = (await response.json<{ headers: Record<string, string> }>()).headers;
    expect(seen["x-edge-secret"]).toBe("test-secret");
    expect(seen["x-client-ip"]).toBe("203.0.113.7");
    expect(seen.cookie).toBeUndefined();
  });

  it("forwards method, path and query and passes the body through", async () => {
    const seen = await (await call("/api/headers?a=1&b=two")).json<{ method: string; url: string }>();
    expect(seen).toMatchObject({ method: "GET", url: "/api/headers?a=1&b=two" });
    const echoed = await post("/api/echo", "hello body");
    expect(await echoed.text()).toBe("hello body");
  });

  it("puts security headers on proxied responses and drops Set-Cookie", async () => {
    const response = await call("/api/headers");
    expect(response.headers.get("x-content-type-options")).toBe("nosniff");
    expect(response.headers.get("strict-transport-security")).toContain("max-age=");
    expect(response.headers.get("content-security-policy")).toContain("default-src 'none'");
    expect(response.headers.get("cache-control")).toBe("no-store");
    expect(response.headers.get("set-cookie")).toBeNull();
  });

  it("does not follow backend redirects", async () => {
    const response = await call("/api/redirect", {}, { ALLOW: "GET /api/redirect" });
    expect(response.status).toBe(302);
  });

  it("answers 500 when the secret is not configured, and never sends a blank one", async () => {
    expect((await call("/api/headers", {}, { EDGE_SECRET: "" })).status).toBe(500);
  });

  it("answers 502 when the backend is down", async () => {
    const response = await call("/api/headers", {}, { BACKEND_ORIGIN: "http://127.0.0.1:4509" });
    expect(response.status).toBe(502);
    expect(await response.json()).toEqual({ error: "backend_unreachable" });
  });

  it("caches the status answer for a minute", async () => {
    const first = await call("/api/status");
    expect(first.headers.get("cache-control")).toBe("public, max-age=60");
    expect((await first.json<{ mode: string }>()).mode).toBe("live");
  });
});

describe("streaming", () => {
  it("passes SSE through without buffering", async () => {
    const response = await call("/api/sse");
    expect(response.headers.get("content-type")).toBe("text/event-stream");
    const reader = response.body!.getReader();
    const decoder = new TextDecoder();
    const started = Date.now();
    const first = decoder.decode((await reader.read()).value);
    const firstAt = Date.now() - started;
    const second = decoder.decode((await reader.read()).value);
    const secondAt = Date.now() - started;
    expect(first).toBe("data: first\n\n");
    expect(second).toBe("data: second\n\n");
    expect(firstAt).toBeLessThan(250);
    expect(secondAt - firstAt).toBeGreaterThan(250);
  });

  it("passes a WebSocket through in both directions with the secret attached", async () => {
    const response = await call("/ws/echo", { headers: { upgrade: "websocket", origin: "https://edge.test" } }, {}, "203.0.113.77");
    expect(response.status).toBe(101);
    const socket = response.webSocket!;
    const messages: string[] = [];
    const received = new Promise<void>((resolve) => {
      socket.addEventListener("message", (event) => {
        messages.push(String(event.data));
        if (messages.length === 2) resolve();
      });
    });
    socket.accept();
    socket.send("ping");
    await received;
    expect(JSON.parse(messages[0])).toEqual({ secret: "test-secret", ip: "203.0.113.77" });
    expect(messages[1]).toBe("ping");
    socket.close();
  });
});
