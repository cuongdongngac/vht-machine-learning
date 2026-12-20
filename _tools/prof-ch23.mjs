// Row ink-profile of a rendered page: prints runs of rows with ink.
// Usage: node prof.mjs <png> [x0 x1 y0 y1 scale1-coords] [thresh]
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
for (let y = Y0; y < Y1; y++) {
  let ink = 0;
  for (let x = X0; x < X1; x += 2) {
    const i = (y * img.width + x) * 4;
    if (d[i] < thresh || d[i + 1] < thresh || d[i + 2] < thresh) { ink++; if (ink > 3) break; }
  }
  const has = ink > 3;
  if (has && s < 0) s = y;
  if (!has && s >= 0) { runs.push([s, y - 1]); s = -1; }
}
if (s >= 0) runs.push([s, Y1 - 1]);
// merge gaps < 6px*scale
const merged = [];
for (const r of runs) {
  const last = merged[merged.length - 1];
  if (last && r[0] - last[1] < 6 * scale) last[1] = r[1];
  else merged.push(r);
}
for (const [a, b] of merged) console.log(`${(a / scale).toFixed(1)} - ${(b / scale).toFixed(1)}`);
