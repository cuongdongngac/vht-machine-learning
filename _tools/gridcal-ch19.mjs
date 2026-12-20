import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
async function firstInk(src, y0, y1, label) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const x0 = 160, w = 940, h = y1 - y0 + 1;
  const d = ctx.getImageData(x0, y0, w, h).data;
  const counts = new Array(w).fill(0);
  for (let c = 0; c < w; c++)
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 500) counts[c]++;
    }
  for (let c = 0; c < w; c++) if (counts[c] >= 3) { console.log(label, 'first ink x=' + (x0 + c)); return; }
}
await firstInk('_work/pages-ch19/p254.png', 415, 430, 'for4sp :');
await firstInk('_work/pages-ch19/p254.png', 437, 452, 'body8sp:');
await firstInk('_work/pages-ch19/p254.png', 455, 470, 'body8sp:');
await firstInk('_work/pages-ch19/p253.png', 180, 195, 'L4sp   :');
await firstInk('_work/pages-ch19/p253.png', 225, 240, 'body8sp:');
