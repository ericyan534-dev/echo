/** First-run set-up: offered once, on Listen, to someone with nothing set up yet. */
import { readHistory } from "./history";
import { readMyWords } from "./mywords";
import { DEFAULT_CARD, readCard } from "./phrases";

const KEY = "echo.setup.v1";

export function offerSetup(store: Storage = localStorage): boolean {
  if (store.getItem(KEY)) return false;
  const card = readCard(store);
  const cardTouched = card.name || card.contactName || card.contactPhone || card.message !== DEFAULT_CARD.message;
  return readMyWords(store).length === 0 && !cardTouched && readHistory(store).length === 0;
}

export function endSetup(store: Storage = localStorage): void {
  try {
    store.setItem(KEY, String(Date.now()));
  } catch {
    /* private mode: offered again next visit */
  }
}
