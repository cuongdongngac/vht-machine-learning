import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
async function lines(src, yA, yB, label) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const x0 = 150, w = 950, H = yB - yA;
  const d0 = ctx.getImageData(x0, yA, w, H).data;
  const bands = [];
  let s = -1;
  for (let r = 0; r < H; r++) {
    let ink = 0;
    for (let c = 0; c < w; c += 2) {
      const i = (r * w + c) * 4;
      if (d0[i] + d0[i + 1] + d0[i + 2] < 600) { ink++; if (ink >= 4) break; }
    }
    if (ink >= 4 && s < 0) s = r;
    if ((ink < 4 || r === H - 1) && s >= 0) { bands.push([s + yA, r + yA]); s = -1; }
  }
  for (const [y0, y1] of bands) {
    const h = y1 - y0 + 1;
    const d = ctx.getImageData(x0, y0, w, h).data;
    const fxs = [];
    for (let r = 0; r < h; r++) {
      for (let c = 20; c < w; c++) {
        const i = (r * w + c) * 4;
        if (d[i] + d[i + 1] + d[i + 2] < 400) { fxs.push(x0 + c); break; }
      }
    }
    fxs.sort((a, b) => a - b);
    console.log(`${label} y${y0}-${y1} medx=${fxs[Math.floor(fxs.length / 2)]} n=${fxs.length}`);
  }
}
await lines('_work/pages-ch19/p254.png', 290, 480, 'p254eval');
