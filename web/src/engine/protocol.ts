/** The page's side of the /ws protocol (docs/PROTOCOL.md). */

export interface Candidate {
  word: string;
  confidence: number;
}

export interface PredictionMsg {
  type: "prediction";
  fragment: string;
  trigger: string;
  served: string;
  final: boolean;
  candidates: Candidate[];
}

export type ServerMsg =
  | PredictionMsg
  | { type: "budget_exhausted" }
  | { type: "session_end"; reason: "time" | "idle" }
  | { type: "need_words" }
  | { type: "transcript"; ok: boolean; words: string[] }
  | { type: "transcript_limit" }
  | { type: "noted"; action: "accept" | "unaccept" | "heard"; word: string }
  | { type: "pong" };

export type ClientMsg =
  | { type: "word"; text: string; start_ms: number; end_ms: number }
  | { type: "silence"; at_ms: number; speech_end_ms?: number }
  | { type: "turn_end" }
  | { type: "acoustic"; kind: string; at_ms: number; confidence: number }
  | { type: "context"; lines: string[] }
  | { type: "reject"; rejected: string[] }
  | { type: "help" }
  | { type: "hints"; words: string[] }
  | { type: "tuning"; pause_ms: number }
  | { type: "segment"; start_ms: number }
  | { type: "accept"; word: string }
  | { type: "unaccept"; word: string }
  | { type: "heard"; word: string }
  | { type: "ping" };

export type Mode = "live" | "replay";

/** Why a session could not start, in the words the page shows. */
export type Refusal = "paused" | "budget_exhausted" | "busy" | "rate_limited" | "offline";

/** Why an open session ended. */
export type Ending = "time" | "idle" | "budget" | "lost" | "closed";

export interface Status {
  live: boolean;
  live_state: string;
  transcription?: boolean;
}

export async function fetchStatus(base = ""): Promise<Status | null> {
  try {
    const r = await fetch(`${base}/api/status`, { cache: "no-store" });
    return r.ok ? ((await r.json()) as Status) : null;
  } catch {
    return null;
  }
}

export interface SessionTicket {
  token: string;
  session_max_s: number;
  idle_s: number;
}

export async function requestSession(mode: Mode, base = ""): Promise<SessionTicket | Refusal> {
  let r: Response;
  try {
    r = await fetch(`${base}/api/session`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ mode }),
    });
  } catch {
    return "offline";
  }
  let body: { state?: string; token?: string; session_max_s?: number; idle_s?: number };
  try {
    body = await r.json();
  } catch {
    return "offline";
  }
  if (body.state === "ready" && body.token) {
    return { token: body.token, session_max_s: body.session_max_s ?? 600, idle_s: body.idle_s ?? 120 };
  }
  const known: Refusal[] = ["paused", "budget_exhausted", "busy", "rate_limited"];
  return known.includes(body.state as Refusal) ? (body.state as Refusal) : "offline";
}

export function socketUrl(token: string, loc: Location = window.location): string {
  const scheme = loc.protocol === "https:" ? "wss:" : "ws:";
  return `${scheme}//${loc.host}/ws?token=${encodeURIComponent(token)}`;
}

export interface ConnectionHandlers {
  onMessage(msg: ServerMsg): void;
  onEnd(ending: Ending): void;
}

/** One open session. Ends exactly once, with a reason. */
export class Connection {
  private ended = false;
  private pending: ClientMsg[] = [];

  private constructor(
    private readonly ws: WebSocket,
    private readonly handlers: ConnectionHandlers,
  ) {
    ws.onopen = () => {
      for (const m of this.pending) ws.send(JSON.stringify(m));
      this.pending = [];
    };
    ws.onmessage = (ev) => {
      let msg: ServerMsg;
      try {
        msg = JSON.parse(String(ev.data)) as ServerMsg;
      } catch {
        return;
      }
      if (msg.type === "session_end") this.end(msg.reason);
      else handlers.onMessage(msg);
    };
    ws.onclose = (ev) => this.end(ev.code === 1000 ? "closed" : "lost");
    ws.onerror = () => this.end("lost");
  }

  static open(token: string, handlers: ConnectionHandlers, url = socketUrl(token)): Connection {
    return new Connection(new WebSocket(url), handlers);
  }

  send(msg: ClientMsg): void {
    if (this.ended) return;
    if (this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg));
    else if (this.ws.readyState === WebSocket.CONNECTING) this.pending.push(msg);
  }

  sendBinary(data: Int16Array): void {
    if (!this.ended && this.ws.readyState === WebSocket.OPEN) this.ws.send(data as Int16Array<ArrayBuffer>);
  }

  close(): void {
    this.end("closed");
  }

  private end(ending: Ending): void {
    if (this.ended) return;
    this.ended = true;
    try {
      this.ws.close(1000);
    } catch {
      /* already closed */
    }
    this.handlers.onEnd(ending);
  }
}
