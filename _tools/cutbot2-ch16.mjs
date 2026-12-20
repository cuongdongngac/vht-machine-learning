import { createCanvas, loadImage } from '@napi-rs/canvas';
import { writeFileSync, readFileSync } from 'node:fs';
const jobs = [
  ['site/public/figures/ch16/fig-16-5.jpg', 150, 295, 150, 33, '_work/cutbot-fig-16-5a.png'],
  ['site/public/figures/ch16/fig-16-6.jpg', 150, 318, 150, 32, '_work/cutbot-fig-16-6a.png'],
  ['site/public/figures/ch16/fig-16-6.jpg', 620, 330, 150, 20, '_work/cutbot-fig-16-6b.png'],
];
for (const [src, x, y, w, h, dest] of jobs) {
  const img = await loadImage(readFileSync(src));
  const c = createCanvas(w * 3, h * 3);
  const ctx = c.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, x, y, w, h, 0, 0, w * 3, h * 3);
  writeFileSync(dest, c.toBuffer('image/png'));
  console.log('wrote', dest);
}
