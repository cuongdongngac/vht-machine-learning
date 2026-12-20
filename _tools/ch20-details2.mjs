// Round-2 detail crops for ch20 (aimed from positioned text).
import fs from 'node:fs';
import path from 'node:path';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';
import { createCanvas } from '@napi-rs/canvas';

const rootDir = path.resolve(import.meta.dirname, '..');
const data = new Uint8Array(fs.readFileSync(path.join(rootDir, 'basic machine learning.pdf')));
const OUT = path.join(rootDir, '_work/ch20-det');
const CROPS = [
  ['p263-bold-luong', 263, 0.10, 0.305, 0.95, 0.395],
  ['p262-sect', 262, 0.50, 0.595, 0.68, 0.628],
  ['p265-bullets2', 265, 0.10, 0.200, 0.95, 0.425],
  ['p265-docthem2', 265, 0.10, 0.460, 0.95, 0.625],
];
const SCALE = 3.0;
const pdf = await getDocument({ data, useSystemFonts: true }).promise;
for (const [name, p, x0, y0, x1, y1] of CROPS) {
  const page = await pdf.getPage(p);
  const vp = page.getViewport({ scale: SCALE });
  const c = createCanvas(Math.ceil(vp.width * (x1 - x0)), Math.ceil(vp.height * (y1 - y0)));
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.translate(-vp.width * x0, -vp.height * y0);
  await page.render({ canvasContext: ctx, viewport: vp }).promise;
  fs.writeFileSync(path.join(OUT, `${name}.png`), c.toBuffer('image/png'));
  console.log(name, c.width + 'x' + c.height);
}
await pdf.destroy();
