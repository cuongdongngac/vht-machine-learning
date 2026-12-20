// Render PDF pages to PNG for proofreading and figure cropping.
// Usage: node _tools/render-pages.mjs --start 95 --end 102 [--scale 2.0] [--out _work/pages]
import fs from 'node:fs';
import path from 'node:path';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';
import { createCanvas } from '@napi-rs/canvas';

const rootDir = path.resolve(import.meta.dirname, '..');
const pdfPath = path.join(rootDir, 'basic machine learning.pdf');

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i !== -1 && process.argv[i + 1] ? process.argv[i + 1] : fallback;
}

const start = parseInt(arg('start', '1'), 10);
const end = parseInt(arg('end', String(start)), 10);
const scale = parseFloat(arg('scale', '2.0'));
const outDir = path.join(rootDir, arg('out', '_work/pages'));
fs.mkdirSync(outDir, { recursive: true });

const data = new Uint8Array(fs.readFileSync(pdfPath));
const doc = await getDocument({ data, useSystemFonts: true }).promise;

for (let p = start; p <= end; p++) {
  const page = await doc.getPage(p);
  const vp = page.getViewport({ scale });
  const canvas = createCanvas(Math.ceil(vp.width), Math.ceil(vp.height));
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  await page.render({ canvasContext: ctx, viewport: vp }).promise;
  const out = path.join(outDir, `p${String(p).padStart(3, '0')}.png`);
  fs.writeFileSync(out, canvas.toBuffer('image/png'));
  console.log(`[render] p.${p} -> ${path.relative(rootDir, out)} (${canvas.width}x${canvas.height})`);
}
