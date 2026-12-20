import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch16/p208.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
const W = img.width;
const full = ctx.getImageData(0, 0, W, img.height).data;
const bands = [];
let s = -1;
for (let c = 550; c < 800; c++) {
  let ink = 0;
  for (let r = 440; r < 482; r++) {
    const i = (r * W + c) * 4;
    if (full[i] + full[i + 1] + full[i + 2] < 380) { ink++; if (ink >= 1) break; }
  }
  if (ink >= 1 && s < 0) s = c;
  if ((ink < 1 || c === 799) && s >= 0) { bands.push([s, c]); s = -1; }
}
console.log('p208 rows[440,482] x[550,800]:', JSON.stringify(bands));
