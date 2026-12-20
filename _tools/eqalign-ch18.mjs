import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch18/p245.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
// 1) line bands y340-450
{
  const x0 = 90, y0 = 340, w = 1000, h = 110;
  const d = ctx.getImageData(x0, y0, w, h).data;
  const out = [];
  let s = -1;
  for (let r = 0; r < h; r++) {
    let ink = 0;
    for (let c = 0; c < w; c++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 600) { ink++; if (ink >= 3) break; }
    }
    if (ink >= 3 && s < 0) s = r;
    if ((ink < 3 || r === h - 1) && s >= 0) { out.push([s + y0, r + y0]); s = -1; }
  }
  console.log('bands:', JSON.stringify(out));
}
// 2) '=' column locator: for a line band, columns whose ink pixels form 2 bars
function eqCols(y0, y1, label) {
  const x0 = 90, w = 1000, h = y1 - y0 + 1;
  const d = ctx.getImageData(x0, y0, w, h).data;
  const cols = [];
  for (let c = 0; c < w; c++) {
    const ys = [];
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 600) ys.push(r);
    }
    // '=' bar pattern: ink in top third and bottom third, gap in middle
    if (ys.length >= 3 && ys.length <= 9) {
      const top = ys.filter((y) => y < h / 2 - 1).length;
      const bot = ys.filter((y) => y > h / 2 + 1).length;
      const mid = ys.length - top - bot;
      if (top >= 1 && bot >= 1 && mid <= 1) cols.push(x0 + c);
    }
  }
  // runs
  const runs = [];
  let s = -1, p = -2;
  for (const c of cols) { if (c > p + 1) { if (s >= 0) runs.push([s, p]); s = c; } p = c; }
  if (s >= 0) runs.push([s, p]);
  console.log(label, JSON.stringify(runs));
}
eqCols(352, 372, 'Y_data?:');
eqCols(398, 418, 'k?:');
eqCols(421, 441, 'sim_func?:');
