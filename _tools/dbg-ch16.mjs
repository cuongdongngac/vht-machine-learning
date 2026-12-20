import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';

const img = await loadImage(readFileSync('_work/pages-ch16/p208.png'));
console.log('img', img.width, img.height);
const c = createCanvas(img.width, img.height);
const ctx = c.getContext('2d');
ctx.drawImage(img, 0, 0);
// sample a horizontal strip through the caption: y=90pt=180px, x=640..1124
const d = ctx.getImageData(640, 180, 484, 1).data;
let ink = 0;
for (let col = 0; col < 484; col++) {
  const i = col * 4;
  if (d[i] + d[i + 1] + d[i + 2] < 380) ink++;
}
console.log('caption-row ink px:', ink, 'of 484');
// column sums in caption zone
const d2 = ctx.getImageData(0, 156, img.width, 248).data;
const sums = [];
for (let col = 640; col < 1124; col += 20) {
  let n = 0;
  for (let r = 0; r < 248; r += 2) {
    const i = (r * img.width + col) * 4;
    if (d2[i] + d2[i + 1] + d2[i + 2] < 380) n++;
  }
  sums.push([col / 2, n]);
}
console.log(JSON.stringify(sums));
