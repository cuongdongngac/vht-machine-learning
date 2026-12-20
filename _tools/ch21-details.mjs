// ch21 verification crops (fractions of PDF page).
import fs from 'node:fs';
import path from 'node:path';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';
import { createCanvas } from '@napi-rs/canvas';

const rootDir = path.resolve(import.meta.dirname, '..');
const data = new Uint8Array(fs.readFileSync(path.join(rootDir, 'basic machine learning.pdf')));
const OUT = path.join(rootDir, '_work/ch21-det');
fs.mkdirSync(OUT, { recursive: true });
const CROPS = [
  ['p268-f7-chuy', 268, 0.10, 0.243, 0.95, 0.272, 3.0],
  ['p268-f7-zero', 268, 0.10, 0.750, 0.95, 0.782, 3.0],
  ['p274-f9-macao', 274, 0.10, 0.412, 0.95, 0.425, 3.0],
  ['p275-f9-power', 275, 0.10, 0.216, 0.95, 0.245, 3.0],
  ['p275-f13-labels', 275, 0.10, 0.796, 0.95, 0.824, 3.0],
  ['p273-f19-luong', 273, 0.10, 0.698, 0.95, 0.726, 3.0],
  ['p277-f6-khuanmat', 277, 0.10, 0.668, 0.95, 0.680, 3.0],
  ['p269-eq12', 269, 0.48, 0.480, 0.62, 0.505, 4.0],
  ['p268-xhat-j', 268, 0.38, 0.768, 0.70, 0.784, 4.0],
  ['p269-box', 269, 0.10, 0.615, 0.90, 0.795, 2.0],
  ['p276-code', 276, 0.08, 0.470, 0.97, 0.910, 2.0],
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
