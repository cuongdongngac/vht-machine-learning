import { createCanvas, loadImage } from '@napi-rs/canvas';
import { writeFileSync, readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const crops = [
  ['_work/pages-ch16/p209.png', 140, 1050, 940, 65, 2, '_work/zoom-ch16-tuj.png'],
  ['_work/pages-ch16/p217.png', 380, 1055, 580, 40, 3, '_work/zoom-ch16-1633.png'],
  ['_work/pages-ch16/p215.png', 650, 1025, 470, 70, 3, '_work/zoom-ch16-1624.png'],
  ['_work/pages-ch16/p217.png', 600, 1120, 360, 45, 3, '_work/zoom-ch16-1634.png'],
  ['_work/pages-ch16/p207.png', 140, 630, 940, 60, 2, '_work/zoom-ch16-thang.png'],
  ['_work/pages-ch16/p208.png', 600, 100, 524, 130, 1, '_work/zoom-ch16-16d3cap.png'],
  ['_work/pages-ch16/p206.png', 980, 180, 144, 1080, 1, '_work/zoom-ch16-rightedge.png'],
  ['_work/pages-ch16/p211.png', 140, 450, 944, 170, 1, '_work/zoom-ch16-fig6bot.png'],
  ['_work/pages-ch16/p208.png', 200, 350, 500, 130, 1, '_work/zoom-ch16-fig3bot.png'],
  ['_work/pages-ch16/p210.png', 140, 425, 944, 120, 1, '_work/zoom-ch16-fig5bot.png'],
  ['_work/pages-ch16/p205.png', 140, 770, 944, 130, 1, '_work/zoom-ch16-fn1.png'],
  ['_work/pages-ch16/p223.png', 140, 280, 944, 440, 1, '_work/zoom-ch16-reading.png'],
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
