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
await strip('_work/pages-ch18/p245.png', '_work/d-sp1.png', 395, 400, 230, 22, 4.0);
await strip('_work/pages-ch18/p245.png', '_work/d-sp2.png', 395, 444, 290, 22, 4.0);
await strip('_work/pages-ch18/p245.png', '_work/d-sp3.png', 150, 378, 350, 22, 4.0);
