import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const T = 600;
async function ctxOf(src) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  return ctx;
}
async function rowCounts(src, x0, y0, w, h, label) {
  const ctx = await ctxOf(src);
  const d = ctx.getImageData(x0, y0, w, h).data;
  const out = [];
  for (let r = 0; r < h; r++) {
    let ink = 0;
    for (let c = 0; c < w; c++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < T) ink++;
    }
    out.push(`${y0 + r}:${ink}`);
  }
  console.log(label, out.join(' '));
}
async function colVals(src, x0, y, n, label) {
  const ctx = await ctxOf(src);
  const d = ctx.getImageData(x0, y, n, 1).data;
  const out = [];
  for (let c = 0; c < n; c++) {
    const i = c * 4;
    const s = d[i] + d[i + 1] + d[i + 2];
    if (s < T) out.push(`${x0 + c}:${s}`);
  }
  console.log(label, out.join(' '));
}
await colVals('_work/pages-ch18/p239.png', 640, 230, 90, 'p239 rightrule:');
await rowCounts('_work/pages-ch18/p239.png', 190, 485, 490, 32, 'p239 botrows:');
await rowCounts('_work/pages-ch18/p240.png', 100, 685, 1020, 110, 'p240 rows685-795:');
