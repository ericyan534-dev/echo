import { describe, expect, it } from "vitest";
import { gapsFrom, pauseFromGaps } from "./calibrate";

const v = (s: string) => [...s].map((c) => c === "s");

describe("calibration", () => {
  it("measures quiet gaps between speech, ignoring lead-in and the end", () => {
    expect(gapsFrom(v("...sss..ssss.....sss......"))).toEqual([200, 500]);
  });
  it("sets the threshold above this person's fluent pauses", () => {
    expect(pauseFromGaps([200, 300, 400, 300, 600, 800, 300, 400, 500, 1200])).toBe(1700);
    expect(pauseFromGaps([200, 200, 200, 200])).toBe(900);
    expect(pauseFromGaps([3000, 3000, 3000, 3000])).toBe(3000);
  });
  it("asks for more reading when there is too little", () => {
    expect(pauseFromGaps([300, 400])).toBeNull();
  });
});
