import { useEffect, useRef, useState } from "preact/hooks";
import { Back, Lock, Unlock } from "./icons";
import type { Settings } from "./settings";

const HOLD_MS = 1500;

/** "Locked", with the way to unlock beside it: press and hold, then confirm.
 * A hold is hard to do by accident and there is no passcode to forget. */
export function LockBar({ settings, patch }: { settings: Settings; patch(p: Partial<Settings>): void }) {
  if (!settings.locked) return null;
  return (
    <div class="lock-bar" role="status">
      <span class="lock-chip">
        <Lock size={20} /> Locked
      </span>
      <Unlocker onUnlock={() => patch({ locked: false })} />
    </div>
  );
}

export function Unlocker({ onUnlock }: { onUnlock(): void }) {
  const [held, setHeld] = useState(false);
  const [holding, setHolding] = useState(false);
  const timer = useRef(0);
  const start = () => {
    if (holding) return;
    setHolding(true);
    timer.current = window.setTimeout(() => {
      setHolding(false);
      setHeld(true);
    }, HOLD_MS);
  };
  const cancel = () => {
    clearTimeout(timer.current);
    setHolding(false);
  };
  useEffect(() => () => clearTimeout(timer.current), []);

  if (held)
    return (
      <span class="lock-confirm">
        <button type="button" class="btn btn-primary btn-small" onClick={onUnlock}>
          <Unlock size={20} /> <span>Unlock editing</span>
        </button>
        <button type="button" class="btn btn-quiet btn-small" onClick={() => setHeld(false)}>
          <Back size={20} /> <span>Keep locked</span>
        </button>
      </span>
    );
  return (
    <button
      type="button"
      class={`btn btn-quiet btn-small hold${holding ? " is-holding" : ""}`}
      style={{ "--hold": `${HOLD_MS}ms` }}
      onPointerDown={(e) => {
        (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
        start();
      }}
      onPointerUp={cancel}
      onPointerCancel={cancel}
      onKeyDown={(e) => {
        if (e.key === " " || e.key === "Enter") {
          e.preventDefault();
          start();
        }
      }}
      onKeyUp={cancel}
      onContextMenu={(e) => e.preventDefault()}
    >
      <Unlock size={20} /> <span>{holding ? "Keep holding" : "Hold to unlock"}</span>
    </button>
  );
}
