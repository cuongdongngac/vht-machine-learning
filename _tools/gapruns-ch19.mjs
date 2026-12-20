import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch19/p252.png'));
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
  for (const c of ink) { if (c > p + 1) { if (s >= 0) rs.push([s, p]); s = c; } p = c; }
  if (s >= 0) rs.push([s, p]);
  console.log(label, JSON.stringify(rs.slice(0, 14)));
}
runs(1052, 1064, 200, 480, 'Y   :');
runs(1074, 1086, 200, 480, 'K   :');
runs(1096, 1108, 200, 480, 'lam :');
runs(1118, 1133, 200, 560, 'lr  :');
runs(1140, 1154, 200, 560, 'maxi:');
runs(1030, 1045, 200, 480, 'cont:');
runs(1227, 1242, 200, 600, 'nrat:');
