import { createCanvas, loadImage } from '@napi-rs/canvas';
import { writeFileSync, readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const crops = [
  ['_work/pages-ch18/p243.png', 140, 1100, 944, 80, 2, '_work/zoom-ch18-cot.png'],
  ['_work/pages-ch18/p243.png', 140, 1170, 944, 80, 2, '_work/zoom-ch18-cot2.png'],
  ['_work/pages-ch18/p243.png', 140, 1240, 944, 80, 2, '_work/zoom-ch18-cot3.png'],
  ['_work/pages-ch18/p243.png', 140, 1300, 944, 60, 2, '_work/zoom-ch18-cot4.png'],
];
for (const [src, x, y, w, h, s, dest] of crops) {
  const img = await loadImage(readFileSync(resolve(root, src)));
  const c = createCanvas(w * s, h * s);
  const ctx = c.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, x, y, w, h, 0, 0, w * s, h * s);
  writeFileSync(resolve(root, dest), c.toBuffer('image/png'));
  console.log('wrote', dest);
}
