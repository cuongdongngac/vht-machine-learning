// Profile non-white pixel bands to find exact figure boxes (scale 2.0 pages).
import { readFileSync } from 'node:fs';
import { createCanvas, loadImage } from '@napi-rs/canvas';

const img = await loadImage(process.argv[2]);
const c = createCanvas(img.width, img.height);
const ctx = c.getContext('2d');
ctx.drawImage(img, 0, 0);
const d = ctx.getImageData(0, 0, img.width, img.height).data;
const W = img.width, H = img.height;
const dark = (i) => d[i] < 250 || d[i + 1] < 250 || d[i + 2] < 250;
// Row profile: count dark pixels per row, print runs.
let runs = [], start = -1;
for (let y = 0; y < H; y++) {
  let n = 0;
  for (let x = 0; x < W; x += 2) if (dark((y * W + x) * 4)) n++;
  if (n > 3) { if (start < 0) start = y; }
  else if (start >= 0) { runs.push([start, y - 1]); start = -1; }
}
if (start >= 0) runs.push([start, H - 1]);
console.log('row runs (y0,y1):', JSON.stringify(runs));
const argY = process.argv.slice(3).map(Number);
if (argY.length === 2) {
  const [fy0, fy1] = argY;
  let x0 = W, x1 = 0;
  for (let y = fy0; y <= fy1; y++)
    for (let x = 0; x < W; x += 1)
      if (dark((y * W + x) * 4)) { if (x < x0) x0 = x; if (x > x1) x1 = x; }
  console.log('x bounds:', x0, x1);
}
