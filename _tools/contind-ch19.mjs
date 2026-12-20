import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
async function firstInk(src, y0, y1, label) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const x0 = 150, w = 950, h = y1 - y0 + 1;
  const d = ctx.getImageData(x0, y0, w, h).data;
  const counts = new Array(w).fill(0);
  for (let c = 0; c < w; c++)
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 500) counts[c]++;
    }
  // first col with >=2 ink px
  for (let c = 0; c < w; c++) if (counts[c] >= 2) { console.log(label, 'first ink x=' + (x0 + c)); return; }
}
await firstInk('_work/pages-ch19/p253.png', 1330, 1352, 'print12sp:');
await firstInk('_work/pages-ch19/p253.png', 1353, 1375, 'printcont:');
await firstInk('_work/pages-ch19/p254.png', 905, 927, 'rs0sp   :');
await firstInk('_work/pages-ch19/p254.png', 928, 950, 'maxitcont:');
await firstInk('_work/pages-ch19/p252.png', 1118, 1133, 'self4sp :');
