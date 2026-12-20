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
await strip('_work/pages-ch19/p248.png', '_work/e-p248a.png', X, 600, W, 480, S);
await strip('_work/pages-ch19/p248.png', '_work/e-p248b.png', X, 1080, W, 220, S);
await strip('_work/pages-ch19/p249.png', '_work/e-cap191.png', X, 330, W, 80, 1.3);
await strip('_work/pages-ch19/p249.png', '_work/e-p249a.png', X, 880, W, 230, S);
await strip('_work/pages-ch19/p250.png', '_work/e-p250a.png', X, 130, W, 120, 1.5);
await strip('_work/pages-ch19/p250.png', '_work/e-p250b.png', X, 830, W, 250, S);
await strip('_work/pages-ch19/p250.png', '_work/e-p250c.png', X, 1290, W, 160, 1.3);
