import { describe, expect, it } from "vitest";
import { CH_TO_CLASS, keepLargest, labelsFromPosteriors, pyRound, TOPOLOGY } from "../src/seg/brainpost";
import { MAX_VOXELS, tilesFor } from "../src/seg/brainct";
import { brainLayers } from "../src/vr/brain3d";

describe("CT brain structures (port of dcv/brain_ct.py)", () => {
  it("rounds halves to even like Python", () => {
    expect([0.5, 1.5, 2.5, 3.2, 2.6].map(pyRound)).toEqual([0, 2, 2, 3, 3]);
  });

  it("keeps the largest 6-connected piece", () => {
    const dims: [number, number, number] = [3, 3, 4];
    const m = new Uint8Array(36);
    m[0] = 1;                                     // a piece of one voxel
    for (const i of [8, 9, 10, 11, 22]) m[i] = 1; // a row of four and one voxel under it (6-connected)
    m[35] = 1;                                    // a corner voxel: touches nothing
    keepLargest(m, dims, new Int32Array(36), new Int32Array(36));
    expect([...m.keys()].filter((i) => m[i])).toEqual([8, 9, 10, 11, 22]);
  });

  it("labels: argmax inside the largest piece of each class", () => {
    const dims: [number, number, number] = [1, 1, 6], V = 6;
    const p = new Float32Array(33 * V);
    for (let i = 0; i < V; i++) p[i] = 1;          // background everywhere...
    // ...but white matter (channel 1) at voxels 0-2 and an island at 5: the island goes back to background
    for (const i of [0, 1, 2, 5]) { p[i] = 0; p[V + i] = 0.9; }
    const lab = labelsFromPosteriors(p, dims);
    expect([...lab]).toEqual([1, 1, 1, 0, 0, 0]);
  });

  it("maps all 33 channels", () => {
    expect(CH_TO_CLASS.length).toBe(33);
    expect(TOPOLOGY.length).toBe(33);
  });

  it("splits only a box over the browser's memory, in two pieces of at least 160 mm", () => {
    expect(tilesFor([160, 192, 160])).toBeNull();
    expect(tilesFor([160, 192, 192])).toEqual({ axis: 1, size: 160 });
    const t = tilesFor([160, 224, 160])!;          // 5.7 M: fits at once
    expect(t).toBeNull();
    const two = tilesFor([160, 224, 192])!;        // 6.9 M: two pieces of 192 along A (5.9 M: too much) -> 160
    expect(two.axis).toBe(1);
    expect(160 * 192 * two.size).toBeLessThanOrEqual(MAX_VOXELS);
    expect(tilesFor([192, 224, 192])).toBeNull();  // even two 160 mm pieces are over: the desktop app
  });

  it("3D: one channel per structure on a ~1 mm grid over their common box", () => {
    // a 4 mm cube (8 × 8 × 8 voxels of 0.5 mm) at (10, 20, 30) and a single voxel at (12, 22, 32)
    const cube = { sub: new Uint8Array(512).fill(1), off: [10, 20, 30] as [number, number, number], dims: [8, 8, 8] as [number, number, number], count: 512 };
    const dot = { sub: new Uint8Array([1]), off: [12, 22, 32] as [number, number, number], dims: [1, 1, 1] as [number, number, number], count: 1 };
    const L = brainLayers([{ grown: cube }, { grown: dot }], [0.5, 0.5, 0.5])!;
    expect(L.n).toBe(2);
    expect(L.dims).toEqual([8, 8, 8]);                 // 4 cells of 1 mm + 2 on each side
    expect(L.lo).toEqual([13, 8, 3]);                  // (x, y, z) mm: 2 cells before the box
    expect(L.size).toEqual([8, 8, 8]);
    const at = (x: number, y: number, z: number, ch: number) => L.data[0][((z * 8 + y) * 8 + x) * 4 + ch];
    expect(at(3, 3, 3, 0)).toBeGreaterThan(128);       // inside the cube
    expect(at(0, 0, 0, 0)).toBe(0);                    // far outside
    expect(at(3, 3, 3, 1)).toBeGreaterThan(0);         // the dot, smoothed, in its own channel
    expect(at(3, 3, 3, 1)).toBeLessThan(128);
  });
});
