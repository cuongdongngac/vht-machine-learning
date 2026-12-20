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
await strip('_work/pages-ch18/p237.png', '_work/d-p237b.png', X, 880, W, 420, S);
await strip('_work/pages-ch18/p238.png', '_work/d-p238a.png', X, 130, W, 430, S);
await strip('_work/pages-ch18/p238.png', '_work/d-p238b.png', X, 1050, W, 280, S);
await strip('_work/pages-ch18/p239.png', '_work/d-p239c.png', X, 1300, W, 190, S);
await strip('_work/pages-ch18/p239.png', '_work/d-dau.png', 600, 570, 240, 55, 2.0);
await strip('_work/pages-ch18/p240.png', '_work/d-denom.png', 650, 1270, 300, 60, 2.5);
await strip('_work/pages-ch18/p240.png', '_work/d-u12.png', 60, 1320, 360, 90, 2.0);
