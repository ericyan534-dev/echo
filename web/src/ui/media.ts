import { useEffect, useState } from "preact/hooks";
import { IdbMediaStore, MemoryMediaStore, mediaKey, type MediaKind, type MediaStore } from "../engine/media";

/** The photos and recordings on this device, loaded once and kept in step
 * with IndexedDB. Photos are object URLs (blob:), recordings stay blobs. */
export const mediaStore: MediaStore = typeof indexedDB === "undefined" ? new MemoryMediaStore() : new IdbMediaStore();

const photos = new Map<string, string>();
const voices = new Map<string, Blob>();
const listeners = new Set<() => void>();
const changed = () => listeners.forEach((l) => l());
const itemOf = (key: string) => key.slice(key.indexOf(":") + 1);

let loaded: Promise<void> | null = null;
export function loadMedia(): Promise<void> {
  loaded ??= (async () => {
    try {
      for (const key of await mediaStore.keys()) {
        const b = await mediaStore.get(key);
        if (!b) continue;
        if (key.startsWith("photo:")) photos.set(itemOf(key), URL.createObjectURL(b));
        else voices.set(itemOf(key), b);
      }
    } catch {
      /* no IndexedDB (private mode): photos and recordings last for this visit */
    }
    changed();
  })();
  return loaded;
}

export const photoFor = (item: string): string | undefined => photos.get(item.trim().toLowerCase());
export const voiceFor = (item: string): Blob | undefined => voices.get(item.trim().toLowerCase());

export async function setMedia(kind: MediaKind, item: string, blob: Blob): Promise<void> {
  const key = mediaKey(kind, item);
  await mediaStore.put(key, blob);
  const id = itemOf(key);
  if (kind === "photo") {
    const old = photos.get(id);
    if (old) URL.revokeObjectURL(old);
    photos.set(id, URL.createObjectURL(blob));
  } else voices.set(id, blob);
  changed();
}

export async function removeMedia(kind: MediaKind, item: string): Promise<void> {
  const key = mediaKey(kind, item);
  await mediaStore.delete(key).catch(() => {});
  const id = itemOf(key);
  if (kind === "photo") {
    const old = photos.get(id);
    if (old) URL.revokeObjectURL(old);
    photos.delete(id);
  } else voices.delete(id);
  changed();
}

/** A word or phrase is gone: so are its photo and recording. */
export async function forgetItem(item: string): Promise<void> {
  await removeMedia("photo", item);
  await removeMedia("voice", item);
}

export async function eraseMedia(): Promise<void> {
  await mediaStore.clear().catch(() => {});
  photos.forEach((u) => URL.revokeObjectURL(u));
  photos.clear();
  voices.clear();
  changed();
}

export const mediaCounts = () => ({ photos: photos.size, voices: voices.size });

/** Re-render when photos or recordings change. */
export function useMedia(): number {
  const [n, setN] = useState(0);
  useEffect(() => {
    const l = () => setN((x) => x + 1);
    listeners.add(l);
    void loadMedia();
    return () => {
      listeners.delete(l);
    };
  }, []);
  return n;
}
