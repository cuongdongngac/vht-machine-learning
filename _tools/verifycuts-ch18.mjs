import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const T = 600;
for (const f of ['fig-18-1', 'fig-18-2', 'fig-18-3']) {
  const img = await loadImage(readFileSync(`site/public/figures/ch18/${f}.jpg`));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(0, 0, img.width, img.height).data;
  let top = -1, bot = -1;
  for (let r = 0; r < img.height; r++) {
    let ink = false;
    for (let c = 0; c < img.width; c++) {
      const i = (r * img.width + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < T) { ink = true; break; }
    }
    if (ink) { if (top < 0) top = r; bot = r; }
  }
  let left = -1, right = -1;
  for (let c = 0; c < img.width; c++) {
    let ink = false;
    for (let r = 0; r < img.height; r++) {
      const i = (r * img.width + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < T) { ink = true; break; }
    }
    if (ink) { if (left < 0) left = c; right = c; }
  }
  console.log(`${f} ${img.width}x${img.height} ink rows ${top}-${bot} cols ${left}-${right}`);
}
