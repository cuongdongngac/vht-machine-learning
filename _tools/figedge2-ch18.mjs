import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync, writeFileSync } from 'node:fs';
async function ctxOf(src) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  return ctx;
}
async function colRange(src, y0, h, label) {
  const ctx = await ctxOf(src);
  const w = 1224;
  const d = ctx.getImageData(0, y0, w, h).data;
  let first = -1, last = -1;
  for (let c = 0; c < w; c++) {
    let ink = 0;
    for (let r = 0; r < h; r += 1) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= 2) break; }
    }
    if (ink >= 2) { if (first < 0) first = c; last = c; }
  }
  console.log(label, 'first=' + first, 'last=' + last);
}
async function rowCounts(src, x0, y0, w, h, label) {
  const ctx = await ctxOf(src);
  const d = ctx.getImageData(x0, y0, w, h).data;
  const out = [];
  for (let r = 0; r < h; r++) {
    let ink = 0;
    for (let c = 0; c < w; c++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) ink++;
    }
    out.push(`${y0 + r}:${ink}`);
  }
  console.log(label, out.join(' '));
}
await colRange('_work/pages-ch18/p240.png', 490, 160, 'p240 row2:');
await colRange('_work/pages-ch18/p244.png', 520, 140, 'p244 row2:');
await rowCounts('_work/pages-ch18/p244.png', 100, 655, 1020, 80, 'p244 rows655-735:');
// corner view p239 top-left
const img = await loadImage(readFileSync('_work/pages-ch18/p239.png'));
const c = createCanvas(360, 220);
const x = c.getContext('2d');
x.fillStyle = '#fff'; x.fillRect(0, 0, 360, 220);
x.imageSmoothingEnabled = false;
x.drawImage(img, 100, 145, 180, 110, 0, 0, 360, 220);
writeFileSync('_work/ch18-corner.png', await c.encode('png'));
console.log('ok corner');
