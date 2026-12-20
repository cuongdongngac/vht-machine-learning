import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const files = ['fig-16-5.jpg', 'fig-16-6.jpg', 'fig-16-7.jpg', 'fig-16-8.jpg', 'fig-16-9.jpg', 'fig-16-10.jpg', 'fig-16-11.jpg'];
for (const f of files) {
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
  // rightmost ink column
  let right = -1;
  for (let c = img.width - 1; c >= 0; c--) {
    let ink = 0;
    for (let r = 0; r < img.height; r++) {
      const i = (r * img.width + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= 2) break; }
    }
    if (ink >= 2) { right = c; break; }
  }
  console.log(f, img.width + 'x' + img.height, 'last-ink-row:', JSON.stringify(bands.slice(-3)), 'rightmost-ink-col:', right);
}
