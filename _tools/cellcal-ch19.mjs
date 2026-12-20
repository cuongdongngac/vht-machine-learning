import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch19/p254.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
function runs(y0, y1, x0, x1, label) {
  const w = x1 - x0, h = y1 - y0 + 1;
  const d = ctx.getImageData(x0, y0, w, h).data;
  const ink = [];
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 500) { ink.push(x0 + c); break; }
    }
  }
  const rs = [];
  let s = -1, p = -2;
  for (const c of ink) { if (c > p + 1) { if (s >= 0) rs.push(s); s = c; } p = c; }
  if (s >= 0) rs.push(s);
  console.log(label, JSON.stringify(rs.slice(0, 12)));
}
runs(700, 722, 160, 400, 'rcols:');
runs(928, 950, 160, 400, 'cont :');
