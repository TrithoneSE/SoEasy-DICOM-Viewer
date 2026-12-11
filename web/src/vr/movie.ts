/**
 * The frames of a 3D snapshot movie, as dcv/snapshots.py movie_frames: the camera and the crop box move between the
 * snapshots in list order, colours and scalpel cuts switch half way, an optional pause on each snapshot.
 */
import type { CameraState, Snapshot } from "./view3d";

type V3 = [number, number, number];

export interface MovieSettings {
  frames: number;   // between two snapshots
  hold: number;     // pause on each snapshot
  fps: number;
  loop: boolean;    // back to the first snapshot at the end
}

export const DEFAULT_MOVIE: MovieSettings = { frames: 40, hold: 10, fps: 20, loop: false };

/** [snapshot whose colours and cuts show, time along `order`] for every frame, and the order of the snapshots. */
export function movieFrames(count: number, m: MovieSettings): { frames: [number, number][]; order: number[] } {
  const order = [...Array(count).keys(), ...(m.loop && count > 1 ? [0] : [])];
  const frames: [number, number][] = [];
  const n = Math.max(1, Math.round(m.frames)), hold = Math.max(0, Math.round(m.hold));
  order.forEach((i, k) => {
    for (let h = 0; h < hold; h++) frames.push([i, k]);
    if (k + 1 < order.length) for (let f = 0; f < n; f++) frames.push([f >= n / 2 ? order[k + 1] : i, k + f / n]);
  });
  if (!hold) frames.push([order[order.length - 1], order.length - 1]);   // with a pause the last one is on screen
  return { frames, order };
}

const lerp = (a: V3, b: V3, f: number): V3 => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: V3): V3 => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** The camera at f (0..1) between a and b: blended axes made orthonormal again.
 *  shortcut: a straight blend, not the desktop's spline; two views turned 180° apart have no direction between them
 *  (the blend passes through zero) — add a snapshot in between, or slerp the orientation if that turns out common. */
export function lerpCamera(a: CameraState, b: CameraState, f: number): CameraState {
  const back = norm(lerp(a.back, b.back, f));
  const r = lerp(a.right, b.right, f), d = dot(r, back);
  const right = norm([r[0] - d * back[0], r[1] - d * back[1], r[2] - d * back[2]]);
  return { center: lerp(a.center, b.center, f), dist: a.dist + (b.dist - a.dist) * f, right, up: cross(back, right), back };
}

/** The crop box of a movie: a snapshot without crop counts as the whole volume, so the cut opens smoothly. */
export function movieCrop(s: Snapshot): { lo: V3; hi: V3 } {
  return s.crop.on ? { lo: s.crop.lo, hi: s.crop.hi } : { lo: [0, 0, 0], hi: [1, 1, 1] };
}

/** Camera and crop box at time t along `order` (frames of movieFrames). */
export function movieView(snaps: Snapshot[], order: number[], t: number): { camera: CameraState; lo: V3; hi: V3 } {
  const k = Math.min(Math.floor(t), order.length - 1), f = t - k;
  const a = snaps[order[k]], b = snaps[order[Math.min(k + 1, order.length - 1)]];
  const ca = movieCrop(a), cb = movieCrop(b);
  return { camera: lerpCamera(a.camera, b.camera, f), lo: lerp(ca.lo, cb.lo, f), hi: lerp(ca.hi, cb.hi, f) };
}
