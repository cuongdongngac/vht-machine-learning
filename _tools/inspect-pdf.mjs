import fs from 'node:fs';
import path from 'node:path';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';

const pdfPath = path.resolve(
  import.meta.dirname,
  '..',
  'basic machine learning.pdf'
);

const data = new Uint8Array(fs.readFileSync(pdfPath));
const doc = await getDocument({ data, useSystemFonts: true }).promise;

console.log('Num pages:', doc.numPages);
const meta = await doc.getMetadata().catch(() => null);
console.log('Metadata:', JSON.stringify(meta?.info, null, 2));

const outline = await doc.getOutline();
console.log('Has outline:', Boolean(outline && outline.length));

async function resolvePageNumber(dest) {
  try {
    let explicit = dest;
    if (typeof dest === 'string') {
      explicit = await doc.getDestination(dest);
    }
    if (Array.isArray(explicit) && explicit[0]) {
      const idx = await doc.getPageIndex(explicit[0]);
      return idx + 1;
    }
  } catch {
    // ignore
  }
  return null;
}

async function dumpOutline(items, depth = 0) {
  for (const item of items) {
    const pageNum = await resolvePageNumber(item.dest);
    console.log(`${'  '.repeat(depth)}- ${item.title} (p.${pageNum ?? '?'})`);
    if (item.items && item.items.length) {
      await dumpOutline(item.items, depth + 1);
    }
  }
}

if (outline && outline.length) {
  console.log('\n--- OUTLINE ---');
  await dumpOutline(outline);
}

console.log('\n--- FIRST 15 PAGES PREVIEW & LARGE HEADINGS ---');
const headingCandidates = [];
for (let p = 1; p <= doc.numPages; p++) {
  const page = await doc.getPage(p);
  const vp = page.getViewport({ scale: 1.0 });
  const content = await page.getTextContent();
  const items = content.items
    .filter((it) => 'str' in it && it.str.trim())
    .map((it) => {
      const h = Math.hypot(it.transform[2], it.transform[3]);
      return {
        str: it.str,
        x: Math.round(it.transform[4]),
        y: Math.round(vp.height - it.transform[5]),
        h: Math.round(h * 10) / 10,
        font: it.fontName,
      };
    });

  if (p <= 12) {
    console.log(`\n=== Page ${p} (${Math.round(vp.width)}x${Math.round(vp.height)}) ===`);
    const lines = items.slice(0, 35).map((i) => `[h=${i.h},x=${i.x},y=${i.y}] ${i.str}`);
    console.log(lines.join('\n'));
  }

  for (const it of items) {
    if (it.h >= 15 && it.str.trim().length >= 3) {
      headingCandidates.push({ p, h: it.h, y: it.y, str: it.str.trim() });
    }
  }
}

console.log('\n--- LARGE TEXT CANDIDATES (h >= 15) ---');
for (const c of headingCandidates.slice(0, 250)) {
  console.log(`p.${c.p} [h=${c.h}, y=${c.y}] ${c.str}`);
}
if (headingCandidates.length > 250) {
  console.log(`... (${headingCandidates.length - 250} more)`);
}
