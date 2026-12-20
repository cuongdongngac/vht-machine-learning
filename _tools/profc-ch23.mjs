// Column ink-profile: prints runs of columns with ink.
// Usage: node profc-ch23.mjs <png> x0 x1 y0 y1 [thresh]
import fs from 'node:fs';
import { loadImage, createCanvas } from '@napi-rs/canvas';
const [png, x0 = 0, x1 = 612, y0 = 0, y1 = 792, thresh = 250] = process.argv.slice(2);
const img = await loadImage(fs.readFileSync(png));
const scale = img.width / 612;
const c = createCanvas(img.width, img.height);
const ctx = c.getContext('2d');
ctx.drawImage(img, 0, 0);
const d = ctx.getImageData(0, 0, img.width, img.height).data;
const X0 = Math.round(+x0 * scale), X1 = Math.round(+x1 * scale);
const Y0 = Math.round(+y0 * scale), Y1 = Math.round(+y1 * scale);
const runs = [];
let s = -1;
for (let x = X0; x < X1; x++) {
  let ink = 0;
  for (let y = Y0; y < Y1; y += 2) {
    const i = (y * img.width + x) * 4;
    if (d[i] < thresh || d[i + 1] < thresh || d[i + 2] < thresh) { ink++; if (ink > 3) break; }
  }
  const has = ink > 3;
  if (has && s < 0) s = x;
  if (!has && s >= 0) { runs.push([s, x - 1]); s = -1; }
}
if (s >= 0) runs.push([s, X1 - 1]);
const merged = [];
for (const r of runs) {
  const last = merged[merged.length - 1];
  if (last && r[0] - last[1] < 6 * scale) last[1] = r[1];
  else merged.push(r);
}
for (const [a, b] of merged) console.log(`${(a / scale).toFixed(1)} - ${(b / scale).toFixed(1)}`);
