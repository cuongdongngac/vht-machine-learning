import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch18/p244.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
function reddest(x0, y0, w, h, label) {
  const d = ctx.getImageData(x0, y0, w, h).data;
  let best = null, bestScore = -1e9, n = 0;
  for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) {
    const i = (r * w + c) * 4;
    const R = d[i], G = d[i + 1], B = d[i + 2];
    if (R + G + B > 700) continue;
    n++;
    const score = R - (G + B) / 2;
    if (score > bestScore) { bestScore = score; best = [R, G, B]; }
  }
  console.log(label, 'n=' + n, 'reddest RGB=', best, 'score=', Math.round(bestScore));
}
reddest(560, 1112, 110, 32, 'NNCF:');
reddest(830, 1138, 110, 30, 'sklearn:');
reddest(700, 1112, 110, 32, 'Python-after-NNCF:');
// also: find any red pixel rows in y1100-1200 to locate text lines
const d = ctx.getImageData(60, 1100, 1100, 110).data;
const rows = [];
for (let r = 0; r < 110; r++) {
  let red = 0, dark = 0;
  for (let c = 0; c < 1100; c++) {
    const i = (r * 1100 + c) * 4;
    const R = d[i], G = d[i + 1], B = d[i + 2];
    if (R + G + B > 700) continue;
    dark++;
    if (R - (G + B) / 2 > 40) red++;
  }
  if (dark > 5) rows.push(`${1100 + r}:dark${dark}/red${red}`);
}
console.log(rows.join(' '));
