/** A response's body, progress(fraction) on the way. Content-Length is only a guide: GitHub Pages compresses the
 *  model in transit, its length is then the compressed one (56 MB) while 58 MB arrive. */
export async function readAll(r: Response, progress: (f: number) => void): Promise<Uint8Array> {
  const total = Number(r.headers.get("Content-Length")) || 0;
  if (!r.body || !total) return new Uint8Array(await r.arrayBuffer());
  const parts: Uint8Array[] = [], reader = r.body.getReader();
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    n += value.length;
    progress(Math.min(1, n / total));
  }
  const out = new Uint8Array(n);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}
