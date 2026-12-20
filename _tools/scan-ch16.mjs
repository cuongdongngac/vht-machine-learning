import { loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const jobs = [
  ['_work/pages-ch16/p209.png', 140, 900, 940, 300],
  ['_work/pages-ch16/p217.png', 380, 1000, 580, 220],
  ['_work/pages-ch16/p215.png', 640, 900, 460, 200],
];
for (const [src, x, y, w, h] of jobs) {
  const img = await loadImage(readFileSync(resolve(root, src)));
  const c = (await import('@napi-rs/canvas')).createCanvas(img.width, img.height);
  const ctx = c.getContext('2d');
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(x, y, w, h).data;
  const rows = [];
  for (let r = 0; r < h; r++) {
    let ink = 0;
    for (let col = 0; col < w; col++) {
      const i = (r * w + col) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) ink++;
    }
    rows.push(ink);
  }
  // group into bands
  const bands = [];
  let s = -1;
  for (let r = 0; r < h; r++) {
    if (rows[r] > 8 && s < 0) s = r;
    if ((rows[r] <= 8 || r === h - 1) && s >= 0) { bands.push([y + s, y + r]); s = -1; }
  }
  console.log(src, JSON.stringify(bands));
}
