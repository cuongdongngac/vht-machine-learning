import { createCanvas, loadImage } from '@napi-rs/canvas';
import { writeFileSync, readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/snap-ch16.png'));
console.log('dims', img.width, img.height);
const c = createCanvas(img.width, img.height);
const ctx = c.getContext('2d');
ctx.drawImage(img, 0, 0);
const d = ctx.getImageData(0, 0, img.width, img.height).data;
const bands = [];
let s = -1;
for (let r = 0; r < img.height; r++) {
  let ink = 0;
  for (let col = 0; col < img.width; col += 3) {
    const i = (r * img.width + col) * 4;
    if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= 3) break; }
  }
  if (ink >= 3 && s < 0) s = r;
  if ((ink < 3 || r === img.height - 1) && s >= 0) { bands.push([s, r]); s = -1; }
}
console.log(JSON.stringify(bands));
// crop last text band (odot para), left part, 2x
const last = bands[bands.length - 1];
const c2 = createCanvas(800, (last[1] - last[0] + 16) * 2);
const x2 = c2.getContext('2d');
x2.imageSmoothingEnabled = false;
x2.drawImage(img, 0, last[0] - 8, 400, last[1] - last[0] + 16, 0, 0, 800, (last[1] - last[0] + 16) * 2);
writeFileSync('_work/snap-ch16-odot.png', c2.toBuffer('image/png'));
