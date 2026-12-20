import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync, writeFileSync } from 'node:fs';
async function view(src, dst, x0, y0, w, h, scale) {
  const img = await loadImage(readFileSync(src));
  const c = createCanvas(Math.round(w * scale), Math.round(h * scale));
  const x = c.getContext('2d');
  x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height);
  x.imageSmoothingEnabled = false;
  x.drawImage(img, x0, y0, w, h, 0, 0, c.width, c.height);
  writeFileSync(dst, await c.encode('png'));
  console.log('ok', dst);
}
await view('_work/pages-ch18/p245.png', '_work/ch18-p245bot.png', 90, 1150, 1050, 330, 1.2);
await view('_work/pages-ch18/p246.png', '_work/ch18-p246a.png', 90, 95, 1050, 560, 1.2);
await view('_work/pages-ch18/p246.png', '_work/ch18-p246b.png', 90, 640, 1050, 560, 1.2);
await view('_work/pages-ch18/p247.png', '_work/ch18-p247.png', 90, 95, 1050, 900, 1.15);
