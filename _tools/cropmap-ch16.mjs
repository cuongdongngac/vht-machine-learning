import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
// Map crop rows -> features for fig6bot (page rows 450-620, x 140-1084)
const img = await loadImage(readFileSync('_work/zoom-ch16-fig6bot.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
function rows(x0, x1, label) {
  const w = x1 - x0;
  const d = ctx.getImageData(x0, 0, w, img.height).data;
  const bands = [];
  let s = -1;
  for (let r = 0; r < img.height; r++) {
    let ink = 0;
    for (let c = 0; c < w; c++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= 2) break; }
    }
    if (ink >= 2 && s < 0) s = r;
    if ((ink < 2 || r === img.height - 1) && s >= 0) { bands.push([s + 450, r + 450]); s = -1; }
  }
  console.log(label, JSON.stringify(bands));
}
rows(180, 300, '(a)-col page-rows:');
rows(640, 760, '(b)-col page-rows:');
rows(0, 944, 'full page-rows:');
