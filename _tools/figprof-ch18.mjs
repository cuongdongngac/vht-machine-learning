import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
async function bands(src, x0, y0, w, h, thresh = 3) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(x0, y0, w, h).data;
  const out = [];
  let s = -1;
  for (let r = 0; r < h; r++) {
    let ink = 0;
    for (let c = 0; c < w; c += 2) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= thresh) break; }
    }
    if (ink >= thresh && s < 0) s = r;
    if ((ink < thresh || r === h - 1) && s >= 0) { out.push([s + y0, r + y0]); s = -1; }
  }
  return out;
}
async function cols(src, x0, y0, w, h, thresh = 3) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(x0, y0, w, h).data;
  const out = [];
  let s = -1;
  for (let c = 0; c < w; c++) {
    let ink = 0;
    for (let r = 0; r < h; r += 2) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= thresh) break; }
    }
    if (ink >= thresh && s < 0) s = c;
    if ((ink < thresh || c === w - 1) && s >= 0) { out.push([s + x0, c + x0]); s = -1; }
  }
  return out;
}
console.log('p239 rows x90-1120 y90-620:');
console.log(JSON.stringify(await bands('_work/pages-ch18/p239.png', 90, 90, 1030, 530)));
console.log('p239 cols y110-360:');
console.log(JSON.stringify(await cols('_work/pages-ch18/p239.png', 60, 110, 1100, 250)));
console.log('p240 rows x90-1150 y90-700:');
console.log(JSON.stringify(await bands('_work/pages-ch18/p240.png', 90, 90, 1060, 610)));
console.log('p244 rows x90-1150 y90-700:');
console.log(JSON.stringify(await bands('_work/pages-ch18/p244.png', 90, 90, 1060, 610)));
