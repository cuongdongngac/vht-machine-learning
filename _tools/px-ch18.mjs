import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch18/p239.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
// sample columns x140-210 at row y230
const d = ctx.getImageData(140, 230, 70, 1).data;
let s = '';
for (let c = 0; c < 70; c++) {
  const i = c * 4;
  s += `${140 + c}:(${d[i]},${d[i + 1]},${d[i + 2]}) `;
}
console.log(s);
