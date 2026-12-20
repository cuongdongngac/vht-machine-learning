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
await strip('_work/pages-ch19/p252.png', '_work/e-eq1914.png', 180, 380, 740, 85, 1.8);
await strip('_work/pages-ch19/p252.png', '_work/e-bnsub.png', 560, 235, 200, 55, 3.0);
await strip('_work/pages-ch19/p251.png', '_work/e-lead251.png', 140, 945, 500, 45, 1.8);
await strip('_work/pages-ch19/p251.png', '_work/e-eq196b.png', 180, 690, 740, 80, 1.6);
await strip('_work/pages-ch19/p251.png', '_work/e-eq1911b.png', 180, 1205, 740, 80, 1.6);
await strip('_work/pages-ch19/p249.png', '_work/e-cap191d.png', 60, 480, 1100, 95, 1.3);
