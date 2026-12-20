import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';

const SCALE = 2; // px per pt
async function bands(page, x0, x1) {
  const img = await loadImage(readFileSync(`_work/pages-ch16/p${page}.png`));
  const c = createCanvas(img.width, img.height);
  const ctx = c.getContext('2d');
  ctx.drawImage(img, 0, 0);
  const w = x1 - x0;
  const d = ctx.getImageData(x0, 0, w, img.height).data;
  const rows = [];
  for (let r = 0; r < img.height; r++) {
    let ink = 0;
    for (let col = 0; col < w; col += 2) {
      const i = (r * w + col) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) ink++;
    }
    rows.push(ink);
  }
  const out = [];
  let s = -1;
  for (let r = 0; r < img.height; r++) {
    if (rows[r] > 6 && s < 0) s = r;
    if ((rows[r] <= 6 || r === img.height - 1) && s >= 0) {
      if (r - s > 3) out.push([s / SCALE, r / SCALE]);
      s = -1;
    }
  }
  console.log(`p${page} x[${x0 / SCALE}-${x1 / SCALE}pt]:`, JSON.stringify(out.map(([a, b]) => [Math.round(a), Math.round(b)])));
}

async function cols(page, y0pt, y1pt) {
  const img = await loadImage(readFileSync(`_work/pages-ch16/p${page}.png`));
  const c = createCanvas(img.width, img.height);
  const ctx = c.getContext('2d');
  ctx.drawImage(img, 0, 0);
  const y0 = y0pt * SCALE; const h = (y1pt - y0pt) * SCALE;
  const d = ctx.getImageData(0, y0, img.width, h).data;
  const colsArr = [];
  for (let col = 0; col < img.width; col++) {
    let ink = 0;
    for (let r = 0; r < h; r += 2) {
      const i = (r * img.width + col) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) ink++;
    }
    colsArr.push(ink);
  }
  const out = [];
  let s = -1;
  for (let col = 0; col < img.width; col++) {
    if (colsArr[col] > 4 && s < 0) s = col;
    if ((colsArr[col] <= 4 || col === img.width - 1) && s >= 0) {
      if (col - s > 4) out.push([s / SCALE, col / SCALE]);
      s = -1;
    }
  }
  console.log(`p${page} y[${y0pt}-${y1pt}pt] cols:`, JSON.stringify(out.map(([a, b]) => [Math.round(a), Math.round(b)])));
}

await bands(208, 640, 1124);
await bands(209, 640, 1124);
await bands(216, 640, 1124);
await cols(206, 92, 342);
await cols(206, 382, 606);
await cols(208, 78, 202);
await cols(209, 77, 267);
await cols(210, 81, 232);
await cols(211, 88, 240);
await cols(213, 81, 296);
await cols(216, 107, 236);
await cols(216, 272, 388);
await cols(220, 79, 407);
await cols(222, 80, 380);
