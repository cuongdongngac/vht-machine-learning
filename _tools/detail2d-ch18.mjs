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
await strip('_work/pages-ch18/p242.png', '_work/d-p242c.png', X, 300, W, 130, S);
await strip('_work/pages-ch18/p242.png', '_work/d-p242d.png', X, 810, W, 140, S);
await strip('_work/pages-ch18/p237.png', '_work/d-cite3.png', 350, 1050, 200, 55, 2.5);
await strip('_work/pages-ch18/p241.png', '_work/d-p241f.png', X, 1430, W, 90, S);
await strip('_work/pages-ch18/p243.png', '_work/d-p243a.png', X, 140, W, 280, S);
await strip('_work/pages-ch18/p243.png', '_work/d-p243b.png', X, 420, W, 280, S);
await strip('_work/pages-ch18/p243.png', '_work/d-p243c.png', X, 920, W, 120, S);
await strip('_work/pages-ch18/p243.png', '_work/d-p243d.png', X, 1040, W, 200, S);
await strip('_work/pages-ch18/p244.png', '_work/d-p244a.png', X, 940, W, 320, S);
