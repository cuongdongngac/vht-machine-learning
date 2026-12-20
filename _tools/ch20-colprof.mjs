// Fine row profile of p262 y 560-640 to place fig-20-2 bottom edge.
import fs from 'node:fs';
import { createCanvas, loadImage } from '@napi-rs/canvas';

const img = await loadImage('_work/fig-prof/p262.png');
const c = createCanvas(img.width, img.height);
const ctx = c.getContext('2d');
ctx.drawImage(img, 0, 0);
const d = ctx.getImageData(0, 0, img.width, img.height).data;
const W = img.width;
for (let y = 560; y <= 640; y++) {
  let n = 0, x0 = W, x1 = 0;
  for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 4;
    if (d[i] < 250 || d[i + 1] < 250 || d[i + 2] < 250) { n++; if (x < x0) x0 = x; if (x > x1) x1 = x; }
  }
  if (n > 0) console.log(y, n, x0 + '-' + x1);
}
