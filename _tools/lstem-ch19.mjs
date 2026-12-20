import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch19/p252.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
for (const T of [500, 650]) {
  const x0 = 150, w = 400, y0 = 1030, h = 16;
  const d = ctx.getImageData(x0, y0, w, h).data;
  const counts = new Array(w).fill(0);
  for (let c = 0; c < w; c++)
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < T) counts[c]++;
    }
  let out = [];
  for (let c = 0; c < w; c++) if (counts[c] >= 2) { out.push(x0 + c); break; }
  console.log('T=' + T, 'first ink x=' + JSON.stringify(out));
}
