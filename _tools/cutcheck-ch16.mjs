import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
for (const f of ['fig-16-5.jpg', 'fig-16-6.jpg']) {
  const img = await loadImage(readFileSync(`site/public/figures/ch16/${f}`));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(0, 0, img.width, img.height).data;
  const bands = [];
  let s = -1;
  for (let r = 0; r < img.height; r++) {
    let ink = 0;
    for (let c = 0; c < img.width; c++) {
      const i = (r * img.width + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= 2) break; }
    }
    if (ink >= 2 && s < 0) s = r;
    if ((ink < 2 || r === img.height - 1) && s >= 0) { bands.push([s, r]); s = -1; }
  }
  console.log(f, img.width, 'x', img.height, 'bottom bands:', JSON.stringify(bands.slice(-6)));
}
