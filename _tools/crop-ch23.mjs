// Crop strips from a rendered page PNG (coords in scale-1.0 points).
// Usage: node _tools/crop-ch23.mjs <png> <out> x0 y0 x1 y1 [x0 y0 x1 y1 ...]
// Multiple boxes stack vertically with 8px gaps.
import fs from 'node:fs';
import { loadImage, createCanvas } from '@napi-rs/canvas';
const [png, out, ...nums] = process.argv.slice(2);
const img = await loadImage(fs.readFileSync(png));
const scale = img.width / 612;
const boxes = [];
for (let i = 0; i + 3 < nums.length; i += 4) boxes.push(nums.slice(i, i + 4).map(Number));
const gap = 8;
const W = Math.max(...boxes.map((b) => Math.round((b[2] - b[0]) * scale)));
const H = boxes.reduce((s, b) => s + Math.round((b[3] - b[1]) * scale), 0) + gap * (boxes.length - 1);
const c = createCanvas(W, H);
const ctx = c.getContext('2d');
ctx.fillStyle = '#ffffff';
ctx.fillRect(0, 0, W, H);
let y = 0;
for (const [x0, y0, x1, y1] of boxes) {
  const sx = Math.round(x0 * scale), sy = Math.round(y0 * scale);
  const w = Math.round((x1 - x0) * scale), h = Math.round((y1 - y0) * scale);
  ctx.drawImage(img, sx, sy, w, h, 0, y, w, h);
  y += h + gap;
}
fs.writeFileSync(out, c.toBuffer('image/png'));
console.log('wrote', out, `${W}x${H}`);
