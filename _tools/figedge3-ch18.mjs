import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const T = 600;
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
      if (d[i] + d[i + 1] + d[i + 2] < T) { ink++; if (ink >= 2) break; }
    }
    if (ink >= 2) { if (first < 0) first = c; last = c; }
  }
  console.log(label, 'first=' + first, 'last=' + last);
}
async function rowDetail(src, x0, y0, w, h, label) {
  const ctx = await ctxOf(src);
  const d = ctx.getImageData(x0, y0, w, h).data;
  const counts = [];
  for (let r = 0; r < h; r++) {
    let ink = 0;
    for (let c = 0; c < w; c++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < T) ink++;
    }
    counts.push(ink);
  }
  let out = [];
  let s = 0, z = counts[0] === 0;
  for (let r = 1; r <= h; r++) {
    const zz = r < h ? counts[r] === 0 : !z;
    if (zz !== z || r === h) {
      const mx = Math.max(...counts.slice(s, r));
      out.push(`${y0 + s}-${y0 + r - 1}:${z ? 0 : mx}`);
      s = r; z = zz;
    }
  }
  console.log(label, out.join(' '));
}
await colRange('_work/pages-ch18/p239.png', 180, 120, 'p239:');
await rowDetail('_work/pages-ch18/p239.png', 130, 135, 560, 45, 'p239 top:');
await rowDetail('_work/pages-ch18/p239.png', 130, 440, 560, 110, 'p239 bot:');
await colRange('_work/pages-ch18/p239.png', 300, 60, 'p239 mid:');
await colRange('_work/pages-ch18/p240.png', 160, 260, 'p240 row1:');
await colRange('_work/pages-ch18/p240.png', 490, 170, 'p240 row2:');
await rowDetail('_work/pages-ch18/p240.png', 100, 640, 1020, 120, 'p240 bot:');
await rowDetail('_work/pages-ch18/p240.png', 100, 135, 1020, 45, 'p240 top:');
await colRange('_work/pages-ch18/p244.png', 160, 290, 'p244 row1:');
await colRange('_work/pages-ch18/p244.png', 520, 310, 'p244 row2:');
await rowDetail('_work/pages-ch18/p244.png', 100, 800, 1020, 130, 'p244 bot:');
await rowDetail('_work/pages-ch18/p244.png', 100, 135, 1020, 45, 'p244 top:');
