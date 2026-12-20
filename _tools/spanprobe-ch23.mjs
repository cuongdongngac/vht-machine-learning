// Dump per-item font spans for lines near given y on a page.
// Usage: node _tools/spanprobe-ch23.mjs <page> <y-center> [tol]
import fs from 'node:fs';
import path from 'node:path';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';
const rootDir = path.resolve(import.meta.dirname, '..');
const data = new Uint8Array(fs.readFileSync(path.join(rootDir, 'basic machine learning.pdf')));
const doc = await getDocument({ data, useSystemFonts: true }).promise;
const pageNo = parseInt(process.argv[2], 10);
const yc = parseFloat(process.argv[3]);
const tol = parseFloat(process.argv[4] || '3.5');
const page = await doc.getPage(pageNo);
const vp = page.getViewport({ scale: 1.0 });
const content = await page.getTextContent();
const items = content.items
  .filter((it) => 'str' in it && it.str.length > 0)
  .map((it) => ({ str: it.str, x: it.transform[4], y: vp.height - it.transform[5], font: it.fontName }))
  .filter((it) => Math.abs(it.y - yc) <= tol)
  .sort((a, b) => a.x - b.x);
for (const it of items) console.log(`${it.font} x=${it.x.toFixed(1)} | ${it.str}`);
