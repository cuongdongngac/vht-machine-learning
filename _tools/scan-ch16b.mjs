import { createCanvas, loadImage } from '@napi-rs/canvas';
import { writeFileSync, readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const img = await loadImage(readFileSync(resolve(root, '_work/pages-ch16/p215.png')));
const c = createCanvas(img.width, img.height);
const ctx = c.getContext('2d');
ctx.drawImage(img, 0, 0);
const x = 200; const y = 940; const w = 900; const h = 130;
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
const bands = [];
let s = -1;
for (let r = 0; r < h; r++) {
  if (rows[r] > 8 && s < 0) s = r;
  if ((rows[r] <= 8 || r === h - 1) && s >= 0) { bands.push([y + s, y + r]); s = -1; }
}
console.log(JSON.stringify(bands));
