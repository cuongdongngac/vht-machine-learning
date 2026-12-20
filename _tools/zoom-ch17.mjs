import { createCanvas, loadImage } from '@napi-rs/canvas';
import { writeFileSync, readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const crops = [
  ['_work/pages-ch17/p226.png', 140, 880, 944, 540, 1, '_work/zoom-ch17-p226a.png'],
  ['_work/pages-ch17/p226.png', 140, 700, 944, 200, 1, '_work/zoom-ch17-p226b.png'],
  ['_work/pages-ch17/p227.png', 140, 380, 944, 180, 1, '_work/zoom-ch17-p227a.png'],
  ['_work/pages-ch17/p227.png', 140, 700, 944, 120, 1, '_work/zoom-ch17-p227b.png'],
  ['_work/pages-ch17/p228.png', 140, 1050, 944, 130, 1, '_work/zoom-ch17-p228a.png'],
  ['_work/pages-ch17/p227.png', 140, 980, 944, 70, 1, '_work/zoom-ch17-abc.png'],
  ['_work/pages-ch17/p233.png', 140, 380, 944, 440, 1, '_work/zoom-ch17-code1.png'],
  ['_work/pages-ch17/p234.png', 140, 120, 944, 220, 1, '_work/zoom-ch17-code2.png'],
  ['_work/pages-ch17/p232.png', 400, 175, 500, 80, 2, '_work/zoom-ch17-176T.png'],
  ['_work/pages-ch17/p236.png', 140, 1240, 944, 60, 2, '_work/zoom-ch17-ng.png'],
  ['_work/pages-ch17/p236.png', 140, 1300, 944, 100, 2, '_work/zoom-ch17-ng2.png'],
  ['_work/pages-ch17/p232.png', 140, 1210, 944, 200, 1, '_work/zoom-ch17-uitem.png'],
  ['_work/pages-ch17/p234.png', 140, 300, 944, 130, 1, '_work/zoom-ch17-code3.png'],
  ['_work/pages-ch17/p230.png', 140, 760, 944, 140, 1, '_work/zoom-ch17-theta.png'],
  ['_work/pages-ch17/p230.png', 140, 900, 944, 140, 1, '_work/zoom-ch17-theta2.png'],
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
