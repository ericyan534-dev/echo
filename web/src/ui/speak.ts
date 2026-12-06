import { SpokenOutput } from "../engine/output";
import { voiceFor } from "./media";

const voice = new SpokenOutput();
let playing: HTMLAudioElement | null = null;

/** Say a word or phrase: in the voice someone recorded for it, if there is
 * one on this device, otherwise in the browser's voice at the chosen speed. */
export function speak(text: string, rate: number): void {
  playing?.pause();
  playing = null;
  const recorded = voiceFor(text);
  if (recorded) {
    if (typeof speechSynthesis !== "undefined") speechSynthesis.cancel();
    const url = URL.createObjectURL(recorded);
    const a = new Audio(url);
    a.onended = () => URL.revokeObjectURL(url);
    playing = a;
    void a.play().catch(() => {
      URL.revokeObjectURL(url);
      voice.setRate(rate);
      voice.present(text);
    });
    return;
  }
  voice.setRate(rate);
  voice.present(text);
}
