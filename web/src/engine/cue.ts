/** The first sound of a word, as a speech therapist gives it as a cue:
 * the consonants before the first vowel ("pl" for plumber, "t" for toaster),
 * or the first letter when the word starts with a vowel. */
export function firstSound(word: string): string {
  const w = word.trim();
  if (!w) return "";
  const m = /^[^aeiouy\s]{1,3}(?=[aeiouy])/i.exec(w);
  return m ? m[0] : w[0];
}
