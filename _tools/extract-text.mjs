import fs from 'node:fs';
import path from 'node:path';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';
import { createCanvas } from '@napi-rs/canvas';

const rootDir = path.resolve(import.meta.dirname, '..');
const pdfPath = path.join(
  rootDir,
  'basic machine learning.pdf'
);
const workDir = path.join(rootDir, '_work', 'text');
fs.mkdirSync(workDir, { recursive: true });

const data = new Uint8Array(fs.readFileSync(pdfPath));
const doc = await getDocument({ data, useSystemFonts: true }).promise;

// 1. Render Cover (Page 1) at scale 2.0 into site/public/figures/cover.jpg
const coverDir = path.join(rootDir, 'site', 'public', 'figures');
fs.mkdirSync(coverDir, { recursive: true });
try {
  const page1 = await doc.getPage(1);
  const vp = page1.getViewport({ scale: 2.0 });
  const canvas = createCanvas(Math.ceil(vp.width), Math.ceil(vp.height));
  const ctx = canvas.getContext('2d');
  await page1.render({ canvasContext: ctx, viewport: vp }).promise;
  const jpgBuf = canvas.toBuffer('image/jpeg', 90);
  fs.writeFileSync(path.join(coverDir, 'cover.jpg'), jpgBuf);
  console.log(`[extract] Rendered cover.jpg (${Math.ceil(vp.width)}x${Math.ceil(vp.height)})`);
} catch (err) {
  console.warn('[extract] Cover render warning:', err.message);
}

// 2. Lossless text extraction for all pages with coordinates & font metrics
const pages = [];
for (let p = 1; p <= doc.numPages; p++) {
  const page = await doc.getPage(p);
  const vp = page.getViewport({ scale: 1.0 });
  const content = await page.getTextContent();

  // Group spans by y-line (within 3pt)
  const rawItems = content.items
    .filter((it) => 'str' in it && it.str.length > 0)
    .map((it) => ({
      str: it.str,
      x: Math.round(it.transform[4] * 10) / 10,
      y: Math.round((vp.height - it.transform[5]) * 10) / 10,
      h: Math.round(Math.hypot(it.transform[2], it.transform[3]) * 10) / 10,
      font: it.fontName,
      hasEOL: Boolean(it.hasEOL),
    }));

  rawItems.sort((a, b) => (Math.abs(a.y - b.y) > 3 ? a.y - b.y : a.x - b.x));

  const lines = [];
  for (const it of rawItems) {
    const prev = lines[lines.length - 1];
    if (prev && Math.abs(prev.y - it.y) <= 3.5) {
      // Join with space if there is a gap or prev didn't end with space
      const needsSpace =
        prev.text.length > 0 &&
        !prev.text.endsWith(' ') &&
        !it.str.startsWith(' ') &&
        !/^[,.;:!?)\]]/.test(it.str);
      prev.text += (needsSpace ? ' ' : '') + it.str;
      prev.maxH = Math.max(prev.maxH, it.h);
      prev.fonts.add(it.font);
    } else {
      lines.push({
        y: it.y,
        x: it.x,
        maxH: it.h,
        fonts: new Set([it.font]),
        text: it.str,
      });
    }
  }

  const cleanLines = lines
    .map((l) => ({
      y: l.y,
      x: l.x,
      h: l.maxH,
      fonts: [...l.fonts],
      text: l.text.replace(/\s+/g, ' ').trim(),
    }))
    .filter((l) => l.text.length > 0);

  pages.push({
    page: p,
    width: Math.round(vp.width),
    height: Math.round(vp.height),
    lines: cleanLines,
  });
}

fs.writeFileSync(path.join(workDir, 'pages.json'), JSON.stringify(pages, null, 2), 'utf8');

// Dump readable full text with page markers & heading/font tags
const dumpLines = [];
for (const pg of pages) {
  dumpLines.push(`\n==================== PAGE ${pg.page} ====================`);
  let prevY = null;
  for (const l of pg.lines) {
    if (prevY !== null && l.y - prevY > 24) {
      dumpLines.push('');
    }
    const tag = l.h >= 20 ? '[H1] ' : l.h >= 16.5 ? '[H2] ' : l.x > 85 ? `[IND:${Math.round(l.x)}] ` : '';
    const fontHint = l.fonts.some((f) => f.endsWith('_f2')) ? '[F2]' : l.fonts.some((f) => f.endsWith('_f3')) ? '[F3]' : '';
    dumpLines.push(`${tag}${fontHint}${l.text}`);
    prevY = l.y;
  }
}

fs.writeFileSync(path.join(workDir, 'book-full.txt'), dumpLines.join('\n') + '\n', 'utf8');
console.log(`[extract] Extracted ${pages.length} pages to _work/text/pages.json and book-full.txt`);
