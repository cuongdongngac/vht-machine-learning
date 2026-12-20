import fs from 'node:fs';
import path from 'node:path';
import { getDocument, OPS } from 'pdfjs-dist/legacy/build/pdf.mjs';

const pdfPath = path.resolve(
  import.meta.dirname,
  '..',
  'Agentic AI Systems- The Complemte guide to building production Agents.pdf'
);

const data = new Uint8Array(fs.readFileSync(pdfPath));
const doc = await getDocument({ data, useSystemFonts: true }).promise;

console.log(`Total pages: ${doc.numPages}`);

const fonts = new Set();
const imagePages = [];
const headings = [];
const tocLines = [];

for (let p = 1; p <= doc.numPages; p++) {
  const page = await doc.getPage(p);
  const vp = page.getViewport({ scale: 1.0 });
  const content = await page.getTextContent();
  const ops = await page.getOperatorList();

  let imgOps = 0;
  let pathOps = 0;
  for (const fn of ops.fnArray) {
    if (
      fn === OPS.paintImageXObject ||
      fn === OPS.paintInlineImageXObject ||
      fn === OPS.paintImageMaskXObject
    ) {
      imgOps++;
    }
    if (fn === OPS.constructPath || fn === OPS.rectangle) {
      pathOps++;
    }
  }
  if (imgOps > 0 || pathOps > 15) {
    imagePages.push({ p, imgOps, pathOps });
  }

  for (const it of content.items) {
    if (!('str' in it)) continue;
    const text = it.str.trim();
    if (!text) continue;
    const h = Math.round(Math.hypot(it.transform[2], it.transform[3]) * 10) / 10;
    const x = Math.round(it.transform[4]);
    const y = Math.round(vp.height - it.transform[5]);
    fonts.add(`${it.fontName} (h=${h})`);

    if (p <= 12) {
      tocLines.push(`p.${p} [h=${h},x=${x},y=${y}] ${text}`);
    }
    if (h >= 16) {
      headings.push({ p, h, x, y, text });
    }
  }
}

console.log('\n=== PAGES 1-12 TEXT ===');
for (const l of tocLines.slice(0, 180)) {
  console.log(l);
}

console.log('\n=== ALL HEADINGS (h >= 16) ===');
for (const h of headings) {
  console.log(`p.${h.p} [h=${h.h}, y=${h.y}] ${h.text}`);
}

console.log('\n=== PAGES WITH IMAGES OR VECTOR GRAPHICS ===');
console.log(JSON.stringify(imagePages, null, 2));

console.log('\n=== DISTINCT FONT+SIZE SAMPLES ===');
console.log([...fonts].sort().slice(0, 40).join('\n'));
