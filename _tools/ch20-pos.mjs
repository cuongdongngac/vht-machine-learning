// Dump positioned text items for ch20 pages to aim crops exactly.
import { readFileSync } from 'node:fs';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';

const data = new Uint8Array(readFileSync('basic machine learning.pdf'));
const pdf = await getDocument({ data, useSystemFonts: true }).promise;
const [, , p0, p1, ...queries] = process.argv;
for (let p = +p0; p <= +p1; p++) {
  const page = await pdf.getPage(p);
  const vp = page.getViewport({ scale: 1 });
  const tc = await page.getTextContent();
  console.log(`--- p${p} (${vp.width.toFixed(0)}x${vp.height.toFixed(0)})`);
  for (const it of tc.items) {
    if (!it.str || !it.str.trim()) continue;
    const hit = queries.length === 0 || queries.some((q) => it.str.includes(q));
    if (!hit) continue;
    const [a, b, c, d, e, f] = it.transform;
    const x = e / vp.width, y = 1 - f / vp.height;
    console.log(`${x.toFixed(3)},${y.toFixed(3)} [${it.fontName}] ${(it.dir === 'rtl' ? '<' : '')}${it.str}`);
  }
}
await pdf.destroy();
