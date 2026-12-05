// A local stand-in for the Fly backend. It runs in Node, outside the Workers runtime.
import { createServer, type Server } from "node:http";
import { createRequire } from "node:module";

// Vite resolves the browser build of `ws`; the Node build is needed here.
const { WebSocketServer } = createRequire(import.meta.url)("ws") as typeof import("ws");

const PORT = 4501;
let server: Server;
let statusHits = 0;

export async function setup() {
  server = createServer((req, res) => {
    const url = new URL(req.url ?? "/", "http://backend");
    if (url.pathname === "/api/status") {
      statusHits += 1;
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ mode: "live", hits: statusHits }));
    } else if (url.pathname === "/api/headers") {
      res.setHeader("content-type", "application/json");
      res.setHeader("set-cookie", "tracker=1");
      res.end(JSON.stringify({ method: req.method, url: req.url, headers: req.headers }));
    } else if (url.pathname === "/api/echo") {
      const chunks: Buffer[] = [];
      req.on("data", (chunk) => chunks.push(chunk));
      req.on("end", () => {
        res.setHeader("content-type", "text/plain");
        res.end(Buffer.concat(chunks));
      });
    } else if (url.pathname === "/api/sse") {
      res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
      res.write("data: first\n\n");
      setTimeout(() => res.end("data: second\n\n"), 400);
    } else if (url.pathname === "/api/redirect") {
      res.writeHead(302, { location: "https://elsewhere.example/" }).end();
    } else {
      res.writeHead(404).end();
    }
  });

  const sockets = new WebSocketServer({ server });
  sockets.on("connection", (socket, req) => {
    socket.send(JSON.stringify({ secret: req.headers["x-edge-secret"], ip: req.headers["x-client-ip"] }));
    socket.on("message", (data, isBinary) => socket.send(data, { binary: isBinary }));
  });

  await new Promise<void>((resolve) => server.listen(PORT, "127.0.0.1", resolve));
}

export async function teardown() {
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
}
