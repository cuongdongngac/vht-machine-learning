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
await strip('_work/pages-ch19/p248.png', '_work/e-eq192.png', 200, 940, 700, 130, 1.6);
await strip('_work/pages-ch19/p249.png', '_work/e-cap191b.png', X, 345, W, 90, 1.3);
await strip('_work/pages-ch19/p249.png', '_work/e-p249b.png', X, 1090, W, 220, S);
await strip('_work/pages-ch19/p251.png', '_work/e-p251a.png', X, 420, W, 360, S);
await strip('_work/pages-ch19/p251.png', '_work/e-p251b.png', X, 810, W, 300, S);
await strip('_work/pages-ch19/p251.png', '_work/e-p251c.png', X, 1100, W, 160, S);
await strip('_work/pages-ch19/p251.png', '_work/e-p251fn.png', X, 1360, W, 120, 1.3);
