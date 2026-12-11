import { describe, expect, it } from "vitest";
import { lerpCamera, movieFrames, movieView } from "../src/vr/movie";
import type { CameraState, Snapshot } from "../src/vr/view3d";

const cam = (back: [number, number, number], right: [number, number, number], dist = 100): CameraState => ({
  center: [0, 0, 0], dist, back, right,
  up: [back[1] * right[2] - back[2] * right[1], back[2] * right[0] - back[0] * right[2], back[0] * right[1] - back[1] * right[0]],
});
const snap = (camera: CameraState, crop: Snapshot["crop"], cuts: Uint32Array | null = null): Snapshot =>
  ({ camera, crop, cuts, tf: {} as Snapshot["tf"], gain: 1, blend: 0, thumb: "" });

describe("3D snapshot movie", () => {
  it("colours and cuts switch half way; pauses on each snapshot; the end as dcv/snapshots.py", () => {
    const { frames, order } = movieFrames(3, { frames: 4, hold: 1, fps: 10, loop: false });
    expect(order).toEqual([0, 1, 2]);
    expect(frames).toEqual([[0, 0], [0, 0], [0, 0.25], [1, 0.5], [1, 0.75], [1, 1], [1, 1], [1, 1.25], [2, 1.5], [2, 1.75], [2, 2]]);
    const loop = movieFrames(2, { frames: 2, hold: 0, fps: 10, loop: true });
    expect(loop.order).toEqual([0, 1, 0]);
    expect(loop.frames).toEqual([[0, 0], [1, 0.5], [1, 1], [0, 1.5], [0, 2]]);
  });

  it("the camera turns through orthonormal axes, exact at the snapshots", () => {
    const a = cam([0, 0, 1], [1, 0, 0], 100), b = cam([1, 0, 0], [0, 0, -1], 200);
    expect(lerpCamera(a, b, 0)).toEqual(a);
    const m = lerpCamera(a, b, 0.5);
    expect(m.dist).toBe(150);
    expect(m.back[0]).toBeCloseTo(Math.SQRT1_2);
    expect(m.back[2]).toBeCloseTo(Math.SQRT1_2);
    const dot = (p: number[], q: number[]) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    expect(dot(m.back, m.right)).toBeCloseTo(0);
    expect(dot(m.up, m.up)).toBeCloseTo(1);
    const e = lerpCamera(a, b, 1);
    e.back.forEach((x, i) => expect(x).toBeCloseTo(b.back[i]));
    e.right.forEach((x, i) => expect(x).toBeCloseTo(b.right[i]));
  });

  it("a snapshot without crop counts as the whole volume: the cut opens gradually", () => {
    const c = cam([0, 0, 1], [1, 0, 0]);
    const snaps = [snap(c, { on: false, lo: [0.3, 0.3, 0.3], hi: [0.6, 0.6, 0.6] }), snap(c, { on: true, lo: [0, 0, 0], hi: [1, 1, 0.5] })];
    expect(movieView(snaps, [0, 1], 0).hi).toEqual([1, 1, 1]);
    expect(movieView(snaps, [0, 1], 0.5).hi).toEqual([1, 1, 0.75]);
    expect(movieView(snaps, [0, 1], 1).hi).toEqual([1, 1, 0.5]);
  });
});
