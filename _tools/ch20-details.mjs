// Detail crops for ch20 verification (fractions of PDF page, scale 2.5).
import { readFileSync, mkdirSync } from 'node:fs';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';
import { createCanvas } from '@napi-rs/canvas';

const SRC = 'basic machine learning.pdf';
const OUT = '_work/ch20-det';
mkdirSync(OUT, { recursive: true });

// [name, pdfPage, x0, y0, x1, y1]
const CROPS = [
  ['p258-eq1-batky', 258, 0.28, 0.185, 0.95, 0.270],
  ['p258-code1', 258, 0.15, 0.420, 0.95, 0.520],
  ['p258-code2', 258, 0.10, 0.520, 0.95, 0.635],
  ['p259-sqrt-box', 259, 0.10, 0.135, 0.95, 0.330],
  ['p259-code', 259, 0.15, 0.520, 0.95, 0.625],
  ['p259-footnotes', 259, 0.10, 0.855, 0.95, 0.950],
  ['p260-sigmai-inline', 260, 0.10, 0.500, 0.95, 0.630],
  ['p260-code', 260, 0.15, 0.650, 0.95, 0.850],
  ['p261-output', 261, 0.15, 0.100, 0.95, 0.190],
  ['p261-singval', 261, 0.10, 0.265, 0.95, 0.300],
  ['p261-sigchain', 261, 0.10, 0.695, 0.95, 0.730],
  ['p262-eq1314', 262, 0.10, 0.700, 0.95, 0.800],
  ['p263-italic-foot', 263, 0.10, 0.775, 0.95, 0.895],
  ['p263-thoa', 263, 0.25, 0.540, 0.75, 0.578],
  ['p264-R960', 264, 0.10, 0.435, 0.95, 0.505],
  ['p264-neusogiay', 264, 0.10, 0.765, 0.95, 0.885],
  ['p264-sublabels', 264, 0.10, 0.240, 0.95, 0.272],
  ['p265-bullets', 265, 0.10, 0.185, 0.95, 0.425],
  ['p265-docthem', 265, 0.10, 0.465, 0.95, 0.635],
];

const SCALE = 2.5;
const data = new Uint8Array(readFileSync(SRC));
const pdf = await getDocument({ data, useSystemFonts: true }).promise;
for (const [name, p, x0, y0, x1, y1] of CROPS) {
  const page = await pdf.getPage(p);
  const vp = page.getViewport({ scale: SCALE });
  const c = createCanvas(Math.ceil(vp.width * (x1 - x0)), Math.ceil(vp.height * (y1 - y0)));
  const ctx = c.getContext('2d');
  ctx.translate(-vp.width * x0, -vp.height * y0);
  await page.render({ canvasContext: ctx, viewport: vp }).promise;
  const { writeFileSync } = await import('node:fs');
  writeFileSync(`${OUT}/${name}.png`, c.toBuffer('image/png'));
  console.log(name, c.width + 'x' + c.height);
}
await pdf.destroy();
