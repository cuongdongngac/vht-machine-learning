import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch18/p245.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
function inkRuns(y0, y1, x0, x1) {
  const w = x1 - x0, h = y1 - y0 + 1;
  const d = ctx.getImageData(x0, y0, w, h).data;
  const ink = [];
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 500) { ink.push(x0 + c); break; }
    }
  }
  const runs = [];
  let s = -1, p = -2;
  for (const c of ink) { if (c > p + 1) { if (s >= 0) runs.push([s, p]); s = c; } p = c; }
  if (s >= 0) runs.push([s, p]);
  return runs;
}
function greenRuns(y0, y1, x0, x1) {
  const w = x1 - x0, h = y1 - y0 + 1;
  const d = ctx.getImageData(x0, y0, w, h).data;
  const ink = [];
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      const R = d[i], G = d[i + 1], B = d[i + 2];
      if (G > 100 && G - R > 40 && G - B > 40) { ink.push(x0 + c); break; }
    }
  }
  const runs = [];
  let s = -1, p = -2;
  for (const c of ink) { if (c > p + 1) { if (s >= 0) runs.push([s, p]); s = c; } p = c; }
  if (s >= 0) runs.push([s, p]);
  return runs;
}
// bands from before: Y_data [359,374], eachrow [381,396], k [403,418], sim [425,440], Ybar ~[447,462], nusers ~[469,484], nitems ~[491,506]
for (const [label, y0, y1] of [['Ydata', 359, 374], ['eachrow', 381, 396], ['k', 403, 418], ['sim', 425, 440], ['Ybar', 447, 462], ['nusers', 469, 484], ['nitems', 491, 506]]) {
  console.log(label, 'ink:', JSON.stringify(inkRuns(y0, y1, 150, 1080)));
  console.log(label, 'green:', JSON.stringify(greenRuns(y0, y1, 150, 1080)));
}
