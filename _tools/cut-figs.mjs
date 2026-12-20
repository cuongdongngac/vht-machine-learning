// Cut figures from rendered page PNGs using a box-spec JSON file.
// Usage: node _tools/cut-figs.mjs _work/fig-boxes/ch07.json
// Spec: { "scale": 2.0, "cuts": [ { "page": 100, "box": [x0,y0,x1,y1],
//   "out": "site/public/figures/ch07/fig-7-1.jpg" } ] }
// Box coords are in PDF points (scale 1.0); pages rendered by render-pages.mjs.
import fs from 'node:fs';
import path from 'node:path';
import { createCanvas, loadImage } from '@napi-rs/canvas';

const rootDir = path.resolve(import.meta.dirname, '..');
const specPath = path.resolve(process.argv[2] || '');
if (!specPath || !fs.existsSync(specPath)) {
  console.error('Usage: node _tools/cut-figs.mjs <spec.json>');
  process.exit(1);
}
const spec = JSON.parse(fs.readFileSync(specPath, 'utf8'));
const scale = spec.scale || 2.0;
const pagesDir = path.join(rootDir, spec.pagesDir || '_work/pages');

for (const cut of spec.cuts) {
  const pageFile = path.join(pagesDir, `p${String(cut.page).padStart(3, '0')}.png`);
  const img = await loadImage(fs.readFileSync(pageFile));
  const [x0, y0, x1, y1] = cut.box.map((v) => Math.round(v * scale));
  const w = x1 - x0;
  const h = y1 - y0;
  const canvas = createCanvas(w, h);
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, x0, y0, w, h, 0, 0, w, h);
  const outPath = path.join(rootDir, cut.out);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, canvas.toBuffer('image/jpeg', 90));
  console.log(`[cut] p.${cut.page} [${cut.box.join(',')}] -> ${cut.out} (${w}x${h})`);
}

// Verify sheet: thumbnails of all cuts side by side for quick review.
const thumbs = [];
for (const cut of spec.cuts) {
  const outPath = path.join(rootDir, cut.out);
  thumbs.push({ cut, img: await loadImage(fs.readFileSync(outPath)) });
}
const thumbW = 520;
const pad = 12;
const labelH = 30;
let sheetH = pad;
const scaled = thumbs.map(({ cut, img }) => {
  const h = Math.round((img.height / img.width) * thumbW);
  sheetH += h + labelH + pad;
  return { cut, img, h };
});
const sheet = createCanvas(thumbW + pad * 2, sheetH);
const sctx = sheet.getContext('2d');
sctx.fillStyle = '#f1f5f9';
sctx.fillRect(0, 0, sheet.width, sheet.height);
let y = pad;
for (const { cut, img, h } of scaled) {
  sctx.fillStyle = '#0f172a';
  sctx.font = '20px sans-serif';
  sctx.fillText(`${cut.out}  (p.${cut.page})`, pad, y + 20);
  y += labelH;
  sctx.drawImage(img, pad, y, thumbW, h);
  y += h + pad;
}
const sheetPath = path.join(
  rootDir,
  spec.verifySheet || '_work/verify-sheet.png'
);
fs.mkdirSync(path.dirname(sheetPath), { recursive: true });
fs.writeFileSync(sheetPath, sheet.toBuffer('image/png'));
console.log(`[cut] verify sheet -> ${path.relative(rootDir, sheetPath)}`);
