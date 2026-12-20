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
await strip('_work/pages-ch19/p248.png', '_work/e-eq192b.png', 180, 1100, 740, 115, 1.6);
await strip('_work/pages-ch19/p249.png', '_work/e-cap191c.png', X, 415, W, 95, 1.3);
await strip('_work/pages-ch19/p251.png', '_work/e-p251d.png', X, 130, W, 200, 1.3);
await strip('_work/pages-ch19/p251.png', '_work/e-eq196.png', 180, 640, 740, 75, 1.6);
await strip('_work/pages-ch19/p251.png', '_work/e-eq1911.png', 180, 1150, 740, 80, 1.6);
await strip('_work/pages-ch19/p252.png', '_work/e-p252a.png', X, 130, W, 330, 1.3);
