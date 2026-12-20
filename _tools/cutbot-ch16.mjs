import { createCanvas, loadImage } from '@napi-rs/canvas';
import { writeFileSync, readFileSync } from 'node:fs';
const jobs = [
  ['site/public/figures/ch16/fig-16-5.jpg', 250, 280, 420, 48],
  ['site/public/figures/ch16/fig-16-6.jpg', 250, 300, 420, 50],
];
for (const [src, x, y, w, h] of jobs) {
  const img = await loadImage(readFileSync(src));
  const c = createCanvas(w * 2, h * 2);
  const ctx = c.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, x, y, w, h, 0, 0, w * 2, h * 2);
  const dest = '_work/cutbot-' + src.split('/').pop().replace('jpg', 'png');
  writeFileSync(dest, c.toBuffer('image/png'));
  console.log('wrote', dest);
}
