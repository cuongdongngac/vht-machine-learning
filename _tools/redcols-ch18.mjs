import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch18/p244.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
function redCols(y0, h, label) {
  const w = 1224;
  const d = ctx.getImageData(0, y0, w, h).data;
  const cols = [];
  for (let c = 0; c < w; c++) {
    let red = 0;
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i] - (d[i + 1] + d[i + 2]) / 2 > 40) red++;
    }
    if (red >= 3) cols.push(c);
  }
  // compress to runs
  const runs = [];
  let s = -1, p = -2;
  for (const c of cols) {
    if (c > p + 2) { if (s >= 0) runs.push([s, p]); s = c; }
    p = c;
  }
  if (s >= 0) runs.push([s, p]);
  console.log(label, JSON.stringify(runs));
}
redCols(1144, 19, 'L1-Muc-NNCF:');
redCols(1173, 18, 'L2-sklearn:');
redCols(1201, 22, 'L3-surprise:');
