import { describe, expect, it } from "vitest";
import { readAll } from "../src/seg/download";

describe("model download", () => {
  it("keeps every byte when more arrive than Content-Length says (compressed in transit)", async () => {
    const parts = [new Uint8Array([1, 2, 3, 4]), new Uint8Array([5, 6, 7]), new Uint8Array([8, 9, 10])];
    const body = new ReadableStream<Uint8Array>({ start(c) { parts.forEach((p) => c.enqueue(p)); c.close(); } });
    const seen: number[] = [];
    const out = await readAll(new Response(body, { headers: { "Content-Length": "8" } }), (f) => seen.push(f));
    expect([...out]).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    expect(seen).toEqual([0.5, 0.875, 1]);
  });
});
