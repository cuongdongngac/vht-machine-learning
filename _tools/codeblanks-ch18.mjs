import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch18/p245.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
const x0 = 140; const w = 940;
const d = ctx.getImageData(x0, 120, w, 1140).data;
const bands = [];
let s = -1;
for (let r = 0; r < 1140; r++) {
  let ink = 0;
  for (let c = 0; c < w; c++) {
    const i = (r * w + c) * 4;
    if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= 3) break; }
  }
  if (ink >= 3 && s < 0) s = r;
  if ((ink < 3 || r === 1139) && s >= 0) { bands.push([s + 120, r + 120]); s = -1; }
}
// print bands with gaps > 30px flagged
let prev = 0;
for (const [a, b] of bands) {
  const gap = a - prev;
  console.log(a, b, gap > 34 ? 'BLANK?' : '');
  prev = b;
}
