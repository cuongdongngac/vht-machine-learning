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
await strip('_work/pages-ch18/p237.png', '_work/d-p237mid.png', X, 620, W, 260, S);
await strip('_work/pages-ch18/p238.png', '_work/d-p238eq.png', X, 830, W, 260, S);
await strip('_work/pages-ch18/p239.png', '_work/d-p239a.png', X, 520, W, 400, S);
await strip('_work/pages-ch18/p239.png', '_work/d-p239b.png', X, 900, W, 420, S);
await strip('_work/pages-ch18/p240.png', '_work/d-p240a.png', X, 790, W, 330, S);
await strip('_work/pages-ch18/p240.png', '_work/d-p240eq.png', X, 1100, W, 280, S);
