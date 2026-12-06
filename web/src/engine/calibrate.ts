/**
 * Guided calibration of the pause threshold. While the person reads a short
 * passage at their own pace, the on-device voice detector marks each 100 ms
 * frame as speech or quiet. The quiet gaps between stretches of speech are
 * the pauses this person makes while talking fluently; a stall should be
 * longer than nearly all of them.
 */

/** Quiet gaps (ms) between speech, from per-frame voice verdicts. */
export function gapsFrom(voiced: boolean[], frameMs = 100): number[] {
  const gaps: number[] = [];
  let seenSpeech = false;
  let run = 0;
  for (const v of voiced) {
    if (v) {
      if (seenSpeech && run > 0) gaps.push(run * frameMs);
      seenSpeech = true;
      run = 0;
    } else if (seenSpeech) {
      run += 1;
    }
  }
  return gaps; // a trailing quiet run is the end of reading, not a pause
}

/** The pause threshold for these gaps: the 90th-percentile gap plus half a
 * second, between 0.9 and 3 s. Null when too little was read to tell. */
export function pauseFromGaps(gaps: number[]): number | null {
  const real = gaps.filter((g) => g >= 150).sort((a, b) => a - b);
  if (real.length < 4) return null;
  const p90 = real[Math.min(real.length - 1, Math.floor(real.length * 0.9))];
  return Math.round(Math.min(3000, Math.max(900, p90 + 500)) / 100) * 100;
}
