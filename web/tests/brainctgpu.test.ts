import { existsSync, readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import { constValue, plan } from "../src/seg/brainct.gpu";
import { readOnnx } from "../src/seg/brainmr.gpu";

// the CT networks the graphics chip runs (brainct.gpu.ts), read from the model the processor build runs; the model is
// not in the repository (downloaded for the desktop build), so the check runs where it is
const MODEL = new URL("../../dcv/models/synthseg_robust_2.0.onnx", import.meta.url);
describe.skipIf(!existsSync(MODEL))("CT brain networks on the graphics chip: the model's layers", () => {
  let m: ReturnType<typeof readOnnx>;
  beforeAll(() => { m = readOnnx(new Uint8Array(readFileSync(MODEL))); });   // not in the describe body: run even when skipped

  it("dequantises the 8-bit weights as numpy does (w_q * w_s)", () => {
    const w = constValue(m.nodes, m.tensors, "unet_conv_downarm_0_1_w");
    expect(w.dims).toEqual([24, 24, 3, 3, 3]);
    expect(w.data[0]).toBeCloseTo(0.007142128888517618, 7);
    expect(w.data[12345]).toBeCloseTo(0.03195997327566147, 7);
    expect(w.data.reduce((a, b) => a + b, 0)).toBeCloseTo(-4.532110045780428, 3);
  });

  it("plans the three U-Nets with the joins, upsamplings and normalisations fused", () => {
    const { steps, reals, out } = plan(m.nodes, m.tensors, "image", "post");
    const count = (op: string) => steps.filter((s) => s.op === op).length;
    expect([count("conv"), count("pool"), count("onehot"), count("softmax")]).toEqual([57, 12, 2, 1]);
    expect(reals[out]).toEqual({ c: 33, level: 0 });
    for (const s of steps) {
      if (s.op !== "conv") continue;
      const w = constValue(m.nodes, m.tensors, s.w);
      // the inputs read (joined, upsampled) are exactly the weights' input channels, on the output's grid
      expect(s.srcs.reduce((t, x) => t + x.c, 0)).toBe(w.dims[1]);
      for (const x of s.srcs) expect(reals[x.id].level - (x.half ? 1 : 0)).toBe(reals[s.out].level);
    }
    // the second U-Net's first layer reads the image and the label U-Net's one-hot labels
    const first2 = steps.find((s) => s.op === "conv" && s.w === "unet2_conv_downarm_0_0_w");
    expect(first2 && first2.op === "conv" && first2.srcs.map((x) => x.c)).toEqual([1, 5]);
  });
});
