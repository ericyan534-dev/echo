/**
 * The SuggestionOutput seam: where a suggested word goes. The card on screen
 * is the default and lives in the interface; spoken output is the browser's
 * own voice. An earpiece or a second display would implement the same
 * interface.
 */
export interface SuggestionOutput {
  present(word: string): void;
}

export class SpokenOutput implements SuggestionOutput {
  constructor(private rate = 0.9) {}

  setRate(rate: number): void {
    this.rate = rate;
  }

  get speaking(): boolean {
    return typeof speechSynthesis !== "undefined" && speechSynthesis.speaking;
  }

  present(word: string): void {
    if (typeof speechSynthesis === "undefined") return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(word);
    u.rate = this.rate;
    u.lang = "en-US";
    speechSynthesis.speak(u);
  }
}
