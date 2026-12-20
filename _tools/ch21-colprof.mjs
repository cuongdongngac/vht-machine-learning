// Column profile within y-band to find image/caption split (scale-2 pages).
import { createCanvas, loadImage } from '@napi-rs/canvas';

const img = await loadImage(process.argv[2]);
const [y0, y1] = process.argv.slice(3).map(Number);
const c = createCanvas(img.width, img.height);
const ctx = c.getContext('2d');
ctx.drawImage(img, 0, 0);
const d = ctx.getImageData(0, 0, img.width, img.height).data;
const W = img.width;
let runs = [], start = -1;
for (let x = 0; x < W; x++) {
  let n = 0;
  for (let y = y0; y <= y1; y += 2) {
    const i = (y * W + x) * 4;
    if (d[i] < 250 || d[i + 1] < 250 || d[i + 2] < 250) n++;
  }
  if (n > 2) { if (start < 0) start = x; }
  else if (start >= 0) { runs.push([start, x - 1]); start = -1; }
}
if (start >= 0) runs.push([start, W - 1]);
console.log('col runs (x0,x1):', JSON.stringify(runs));
