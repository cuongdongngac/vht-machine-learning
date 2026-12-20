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
await strip('_work/pages-ch19/p249.png', '_work/e-p249d.png', X, 565, W, 140, 1.3);
await strip('_work/pages-ch19/p250.png', '_work/e-p250d.png', X, 250, W, 320, S);
await strip('_work/pages-ch19/p250.png', '_work/e-p250e.png', X, 1080, W, 150, 1.3);
// fig 19.1 cols in y230-450
{
  const img = await loadImage(readFileSync('_work/pages-ch19/p249.png'));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const T = 600;
  const y0 = 230, h = 220, w = 1224;
  const d = ctx.getImageData(0, y0, w, h).data;
  let first = -1, last = -1;
  for (let c = 0; c < w; c++) {
    let ink = 0;
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < T) { ink++; if (ink >= 2) break; }
    }
    if (ink >= 2) { if (first < 0) first = c; last = c; }
  }
  console.log('fig cols first=' + first, 'last=' + last);
  // title row cols y165-210
  const d2 = ctx.getImageData(0, 165, w, 45).data;
  let f2 = -1, l2 = -1;
  for (let c = 0; c < w; c++) {
    let ink = 0;
    for (let r = 0; r < 45; r++) {
      const i = (r * w + c) * 4;
      if (d2[i] + d2[i + 1] + d2[i + 2] < T) { ink++; if (ink >= 2) break; }
    }
    if (ink >= 2) { if (f2 < 0) f2 = c; l2 = c; }
  }
  console.log('title cols first=' + f2, 'last=' + l2);
}
