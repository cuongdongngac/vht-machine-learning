// ch22 verification crops (fractions of PDF page).
import fs from 'node:fs';
import path from 'node:path';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';
import { createCanvas } from '@napi-rs/canvas';

const rootDir = path.resolve(import.meta.dirname, '..');
const data = new Uint8Array(fs.readFileSync(path.join(rootDir, 'basic machine learning.pdf')));
const OUT = path.join(rootDir, '_work/ch22-det');
fs.mkdirSync(OUT, { recursive: true });
const CROPS = [
  ['p283-f10-bold', 283, 0.10, 0.170, 0.95, 0.250, 3.0],
  ['p284-f12-bold', 284, 0.10, 0.265, 0.95, 0.292, 3.0],
  ['p284-nabla', 284, 0.58, 0.652, 0.85, 0.668, 4.0],
  ['p286-eq18', 286, 0.24, 0.775, 0.48, 0.800, 3.0],
  ['p287-eq25', 287, 0.20, 0.755, 0.46, 0.778, 4.0],
  ['p289-x0x1', 289, 0.15, 0.270, 0.60, 0.296, 3.0],
  ['p289-ketqua', 289, 0.10, 0.730, 0.30, 0.748, 3.0],
  ['p281-f4-disc', 281, 0.10, 0.752, 0.95, 0.782, 3.0],
];
const pdf = await getDocument({ data, useSystemFonts: true }).promise;
for (const [name, p, x0, y0, x1, y1, scale] of CROPS) {
  const page = await pdf.getPage(p);
  const vp = page.getViewport({ scale });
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
