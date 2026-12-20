import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync, writeFileSync } from 'node:fs';
async function strip(src, dst, x0, y0, w, h, scale) {
  const img = await loadImage(readFileSync(src));
  const c = createCanvas(Math.round(w * scale), Math.round(h * scale));
  const x = c.getContext('2d');
  x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height);
  x.imageSmoothingEnabled = false;
  x.drawImage(img, x0, y0, w, h, 0, 0, c.width, c.height);
  writeFileSync(dst, await c.encode('png'));
  console.log('ok', dst);
}
const X = 60, W = 1100, S = 1.15;
await strip('_work/pages-ch18/p243.png', '_work/d-p243e.png', X, 700, W, 220, S);
await strip('_work/pages-ch18/p243.png', '_work/d-p243f.png', X, 1230, W, 220, S);
await strip('_work/pages-ch18/p244.png', '_work/d-p244b.png', X, 1290, W, 160, S);
// color sample: NNCF vs sklearn vs Python on p244 (approx rows from d-p244a mapping)
const img = await loadImage(readFileSync('_work/pages-ch18/p244.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
function reddest(x0, y0, w, h, label) {
  const d = ctx.getImageData(x0, y0, w, h).data;
  let best = null, bestScore = -1e9;
  for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) {
    const i = (r * w + c) * 4;
    const R = d[i], G = d[i + 1], B = d[i + 2];
    if (R + G + B > 700) continue;
    const score = R - (G + B) / 2;
    if (score > bestScore) { bestScore = score; best = [R, G, B]; }
  }
  console.log(label, 'reddest RGB=', best, 'score=', Math.round(bestScore));
}
// NNCF approx page x560-660 y1155-1185; sklearn x830-930 y1185-1215; Python x700-800 y1155-1185
reddest(560, 1150, 110, 40, 'NNCF:');
reddest(830, 1185, 110, 35, 'sklearn:');
reddest(700, 1150, 110, 40, 'Python-after-NNCF:');
