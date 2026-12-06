import { SpokenOutput } from "../engine/output";

const voice = new SpokenOutput();

/** Say something aloud in the browser's own voice, at the person's chosen speed. */
export function speak(text: string, rate: number): void {
  voice.setRate(rate);
  voice.present(text);
}
