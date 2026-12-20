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
await strip('_work/pages-ch19/p253.png', '_work/e-code6.png', X, 700, W, 200, S);
await strip('_work/pages-ch19/p253.png', '_work/e-code7.png', X, 990, W, 320, S);
await strip('_work/pages-ch19/p254.png', '_work/e-code8.png', X, 855, W, 175, S);
await strip('_work/pages-ch19/p252.png', '_work/e-code9.png', X, 1290, W, 90, S);
