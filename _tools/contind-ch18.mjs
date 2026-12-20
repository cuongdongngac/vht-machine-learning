import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync, writeFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch18/p245.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
// continuation line '(' x-start: scan rows y950-980 for first ink x per row
{
  const d = ctx.getImageData(150, 950, 500, 30).data;
  for (let r = 0; r < 30; r++) {
    for (let c = 0; c < 500; c++) {
      const i = (r * 500 + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 500) { console.log('row', 950 + r, 'first ink x=', 150 + c); break; }
    }
  }
}
// text crop p242 y940-1260
async function strip(src, dst, x0, y0, w, h, scale) {
  const im = await loadImage(readFileSync(src));
  const c = createCanvas(Math.round(w * scale), Math.round(h * scale));
  const x = c.getContext('2d');
  x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height);
  x.imageSmoothingEnabled = false;
  x.drawImage(im, x0, y0, w, h, 0, 0, c.width, c.height);
  writeFileSync(dst, await c.encode('png'));
  console.log('ok', dst);
}
await strip('_work/pages-ch18/p242.png', '_work/d-p242e.png', 60, 940, 1100, 320, 1.15);
