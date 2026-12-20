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
await strip('_work/pages-ch19/p255.png', '_work/e-p255a.png', X, 130, W, 240, S);
await strip('_work/pages-ch19/p255.png', '_work/e-p255b.png', X, 370, W, 240, S);
await strip('_work/pages-ch19/p255.png', '_work/e-p255c.png', X, 610, W, 240, S);
await strip('_work/pages-ch19/p255.png', '_work/e-p255d.png', X, 850, W, 330, S);
