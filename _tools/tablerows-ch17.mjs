import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch17/p228.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
const x0 = 190; const w = 480;
const d = ctx.getImageData(x0, 140, w, 300).data;
const bands = [];
let s = -1;
for (let r = 0; r < 300; r++) {
  let ink = 0;
  for (let c = 0; c < w; c++) {
    const i = (r * w + c) * 4;
    if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= 2) break; }
  }
  if (ink >= 2 && s < 0) s = r;
  if ((ink < 2 || r === 299) && s >= 0) { bands.push([s + 140, r + 140]); s = -1; }
}
console.log('p228 table-strip rows:', JSON.stringify(bands));
