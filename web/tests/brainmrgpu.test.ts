import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { readOnnxWeights } from "../src/seg/brainmr.gpu";

// the weights the graphics-chip network reads from mrbrain.onnx = the desktop's (dcv/models/brain_mindmap16.npz)
describe("readOnnxWeights", () => {
  const w = readOnnxWeights(new Uint8Array(readFileSync(new URL("../../dcv/models/brain_mindmap16.onnx", import.meta.url))));
  it("finds every layer with its shape", () => {
    for (let i = 0; i < 13; i++) {
      expect(w.get(`w${i}`)!.dims).toEqual([16, i ? 16 : 1, 3, 3, 3]);
      expect(w.get(`g${i}`)!.data.length).toBe(16);
      expect(w.get(`b${i}`)!.data.length).toBe(16);
    }
    expect(w.get("wc")!.dims).toEqual([18, 16, 1, 1, 1]);
    expect(w.get("bc")!.data.length).toBe(18);
  });
  it("reads the values of the npz", () => {
    expect(w.get("w0")!.data[0]).toBe(Math.fround(-0.14088918));
    expect(w.get("w12")!.data.at(-1)).toBe(Math.fround(-0.34407583));
    expect(w.get("bc")!.data[17]).toBe(Math.fround(-0.9078607));
    expect(w.get("w6")!.data.reduce((a, v) => a + v, 0)).toBeCloseTo(-162.598935, 3);
  });
});
