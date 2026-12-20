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
await strip('_work/pages-ch18/p238.png', '_work/d-p238d.png', 60, 1300, 1100, 190, 1.15);
await strip('_work/pages-ch18/p241.png', '_work/d-p241g.png', 60, 130, 1100, 130, 1.15);
await strip('_work/pages-ch18/p241.png', '_work/d-p241h.png', 60, 420, 1100, 240, 1.15);
