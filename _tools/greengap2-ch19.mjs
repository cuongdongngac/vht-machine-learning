import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch19/p253.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
const x0 = 150, w = 950, yA = 400, H = 300;
const d0 = ctx.getImageData(x0, yA, w, H).data;
const bands = [];
let s = -1;
for (let r = 0; r < H; r++) {
  let ink = 0;
  for (let c = 0; c < w; c += 2) {
    const i = (r * w + c) * 4;
    if (d0[i] + d0[i + 1] + d0[i + 2] < 600) { ink++; if (ink >= 4) break; }
  }
  if (ink >= 4 && s < 0) s = r;
  if ((ink < 4 || r === H - 1) && s >= 0) { bands.push([s + yA, r + yA]); s = -1; }
}
for (const [y0, y1] of bands) {
  const h = y1 - y0 + 1;
  const d = ctx.getImageData(x0, y0, w, h).data;
  let gx = -1;
  for (let c = 0; c < w && gx < 0; c++) {
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i + 1] > 100 && d[i + 1] - d[i] > 40 && d[i + 1] - d[i + 2] > 40) { gx = x0 + c; break; }
    }
  }
  if (gx < 0) continue;
  let ws = -1;
  for (let c = gx - x0 - 1; c >= 0; c--) {
    let allwhite = true;
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 500) { allwhite = false; break; }
    }
    if (allwhite) ws = c; else break;
  }
  console.log(`y${y0}-${y1} green@${gx} pregap=${ws < 0 ? 0 : gx - x0 - ws}px`);
}
