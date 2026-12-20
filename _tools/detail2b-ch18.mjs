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
await strip('_work/pages-ch18/p239.png', '_work/d-dau2.png', 740, 590, 160, 60, 2.0);
await strip('_work/pages-ch18/p237.png', '_work/d-cite.png', 200, 1000, 220, 50, 2.5);
await strip('_work/pages-ch18/p237.png', '_work/d-p237c.png', X, 1300, W, 140, S);
await strip('_work/pages-ch18/p238.png', '_work/d-p238c.png', X, 560, W, 290, S);
await strip('_work/pages-ch18/p241.png', '_work/d-p241a.png', X, 250, W, 170, S);
await strip('_work/pages-ch18/p241.png', '_work/d-p241b.png', X, 660, W, 140, S);
await strip('_work/pages-ch18/p241.png', '_work/d-p241c.png', X, 870, W, 190, S);
