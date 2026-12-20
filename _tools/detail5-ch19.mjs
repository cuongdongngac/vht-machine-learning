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
await strip('_work/pages-ch19/p251.png', '_work/e-eq196c.png', 180, 755, 740, 75, 1.6);
await strip('_work/pages-ch19/p251.png', '_work/e-eq1911c.png', 180, 1285, 740, 75, 1.6);
await strip('_work/pages-ch19/p252.png', '_work/e-eq1914b.png', 180, 440, 740, 70, 1.8);
await strip('_work/pages-ch19/p251.png', '_work/e-lead251b.png', 140, 972, 500, 45, 1.8);
await strip('_work/pages-ch19/p249.png', '_work/e-p249c.png', 60, 690, 1100, 130, 1.3);
