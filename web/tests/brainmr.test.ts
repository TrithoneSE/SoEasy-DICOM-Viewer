import { describe, expect, it } from "vitest";
import { normalise, scale255 } from "../src/seg/brainmr";

describe("MR brain structures (port of dcv/brain.py)", () => {
  it("scales to 0..255 with the top 2 % of the non-zero voxels saturated", () => {
    const d = new Float32Array(1000);
    for (let i = 0; i < 1000; i++) d[i] = i;                    // 999 non-zero: the top 19 saturate
    const s = scale255(d);
    expect(s[0]).toBe(0);
    expect(s[999]).toBe(255);
    expect(s[985]).toBe(255);
    expect(s[970]).toBeLessThan(255);
    expect(s[500]).toBeCloseTo(500 * 255 / 980.019, 0);
  });

  it("ignores a few negative values (under 2 %), not many", () => {
    const d = new Float32Array(1000).fill(100);
    d[0] = -50;
    expect(scale255(d)[0]).toBe(0);                             // clipped: the scale starts at 0
    for (let i = 0; i < 100; i++) d[i] = -50;
    const s = scale255(d);
    expect(s[0]).toBe(0);
    expect(s[500]).toBeGreaterThan(0);                          // the scale starts at -50
  });

  it("normalises by the 5th and 95th percentile of all voxels", () => {
    const c = new Float32Array(100);
    for (let i = 0; i < 100; i++) c[i] = i;                     // 5th = 5, 95th = 94
    const x = normalise(c);
    expect(x[5]).toBe(0);
    expect(x[94]).toBe(1);
    expect(x[0]).toBeCloseTo(-5 / 89, 6);                       // no clamp
  });
});
