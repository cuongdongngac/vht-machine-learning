import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch16/p211.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
function rows(x0, x1, r0, r1, label) {
  const w = x1 - x0;
  const d = ctx.getImageData(x0, r0, w, r1 - r0).data;
  const bands = [];
  let s = -1;
  for (let r = 0; r < r1 - r0; r++) {
    let ink = 0;
    for (let c = 0; c < w; c++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= 2) break; }
    }
    if (ink >= 2 && s < 0) s = r;
    if ((ink < 2 || r === r1 - r0 - 1) && s >= 0) { bands.push([s + r0, r + r0]); s = -1; }
  }
  console.log(label, JSON.stringify(bands));
}
rows(340, 400, 460, 620, 'p211 (a)-col:');
rows(800, 860, 460, 620, 'p211 (b)-col:');
rows(280, 340, 460, 620, 'p211 caption-left:');
