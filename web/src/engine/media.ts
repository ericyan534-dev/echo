/** Photos and recorded voices on words and phrases. They stay in this
 * browser (IndexedDB) and in the backup file; no request ever carries them. */

export type MediaKind = "photo" | "voice";

/** One key per kind and item. Words and phrases share by text, so a photo of
 * Priya shows wherever "Priya" does. */
export const mediaKey = (kind: MediaKind, item: string): string => `${kind}:${item.trim().toLowerCase()}`;

export const PHOTO_SIDE = 512;
export const MAX_RECORDING_MS = 6000;
/** Biggest single photo or recording accepted from a backup file. */
const MAX_ITEM_BYTES = 2 * 1024 * 1024;
/** Biggest backup file Echo writes or reads. */
export const MAX_BACKUP_BYTES = 25 * 1024 * 1024;

/** Scale to fit a square of `max`, never up. */
export function fitWithin(w: number, h: number, max = PHOTO_SIDE): { w: number; h: number } {
  const s = Math.min(1, max / Math.max(w, h));
  return { w: Math.max(1, Math.round(w * s)), h: Math.max(1, Math.round(h * s)) };
}

const mb = (n: number) => (n / (1024 * 1024)).toFixed(1);

/** A plain message when a backup is over the limit, or null. */
export function backupTooLarge(bytes: number): string | null {
  if (bytes <= MAX_BACKUP_BYTES) return null;
  return `This backup would be ${mb(bytes)} MB, more than the ${mb(MAX_BACKUP_BYTES)} MB a backup can hold. Remove some photos or recordings, then save again.`;
}

export interface MediaEntry {
  key: string;
  type: string;
  bytes: Uint8Array;
}

export function toBase64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

export function fromBase64(b64: string): Uint8Array {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

export type EncodedMedia = Record<string, { type: string; data: string }>;

export function encodeMedia(entries: MediaEntry[]): EncodedMedia {
  const out: EncodedMedia = {};
  for (const e of entries) out[e.key] = { type: e.type, data: toBase64(e.bytes) };
  return out;
}

const KEY_RE = /^(photo|voice):.{1,200}$/;

/** Read the media part of a backup file, keeping only photos and recordings
 * of a sane size under well-formed keys. */
export function decodeMedia(raw: unknown): MediaEntry[] {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return [];
  const out: MediaEntry[] = [];
  for (const [key, v] of Object.entries(raw as Record<string, unknown>)) {
    if (!KEY_RE.test(key) || !v || typeof v !== "object") continue;
    const { type, data } = v as { type?: unknown; data?: unknown };
    if (typeof type !== "string" || typeof data !== "string") continue;
    const kind = key.startsWith("photo:") ? "image/" : "audio/";
    if (!type.startsWith(kind) || data.length > (MAX_ITEM_BYTES * 4) / 3 + 4) continue;
    try {
      out.push({ key, type, bytes: fromBase64(data) });
    } catch {
      /* not base64: skipped */
    }
  }
  return out;
}

/** Where the media live. The browser uses IndexedDB; tests use memory. */
export interface MediaStore {
  get(key: string): Promise<Blob | undefined>;
  put(key: string, blob: Blob): Promise<void>;
  delete(key: string): Promise<void>;
  keys(): Promise<string[]>;
  clear(): Promise<void>;
}

export class MemoryMediaStore implements MediaStore {
  private m = new Map<string, Blob>();
  async get(k: string) {
    return this.m.get(k);
  }
  async put(k: string, b: Blob) {
    this.m.set(k, b);
  }
  async delete(k: string) {
    this.m.delete(k);
  }
  async keys() {
    return [...this.m.keys()];
  }
  async clear() {
    this.m.clear();
  }
}

const DB = "echo-media";
const STORE = "media";

export class IdbMediaStore implements MediaStore {
  private db: Promise<IDBDatabase> | null = null;
  private open(): Promise<IDBDatabase> {
    this.db ??= new Promise((resolve, reject) => {
      const req = indexedDB.open(DB, 1);
      req.onupgradeneeded = () => req.result.createObjectStore(STORE);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    return this.db;
  }
  private async run<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
    const db = await this.open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const req = f(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(req.result);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  }
  get(k: string) {
    return this.run("readonly", (s) => s.get(k) as IDBRequest<Blob | undefined>);
  }
  async put(k: string, b: Blob) {
    await this.run("readwrite", (s) => s.put(b, k));
  }
  async delete(k: string) {
    await this.run("readwrite", (s) => s.delete(k));
  }
  async keys() {
    return (await this.run("readonly", (s) => s.getAllKeys())).map(String);
  }
  async clear() {
    await this.run("readwrite", (s) => s.clear());
  }
}

/** Everything in a store, for the backup file. */
export async function exportMedia(store: MediaStore): Promise<MediaEntry[]> {
  const out: MediaEntry[] = [];
  for (const key of await store.keys()) {
    const b = await store.get(key);
    if (b) out.push({ key, type: b.type, bytes: new Uint8Array(await b.arrayBuffer()) });
  }
  return out;
}

export async function importMedia(store: MediaStore, entries: MediaEntry[]): Promise<number> {
  for (const e of entries) await store.put(e.key, new Blob([e.bytes as BlobPart], { type: e.type }));
  return entries.length;
}
