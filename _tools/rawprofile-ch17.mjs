import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';

async function profile(page) {
  const img = await loadImage(readFileSync(`_work/pages-ch17/p${page}.png`));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const W = img.width; const H = img.height;
  const full = ctx.getImageData(0, 0, W, H).data;
  const inkAt = (r, c) => {
    const i = (r * W + c) * 4;
    return full[i] + full[i + 1] + full[i + 2] < 380 ? 1 : 0;
  };
  const rows = [];
  let s = -1;
  for (let r = 0; r < H; r++) {
    let ink = 0;
    for (let c = 60; c < W - 20; c++) { ink += inkAt(r, c); if (ink >= 2) break; }
    if (ink >= 2 && s < 0) s = r;
    if ((ink < 2 || r === H - 1) && s >= 0) { rows.push([s, r]); s = -1; }
  }
  console.log(`p${page} rows(px):`, JSON.stringify(rows.slice(0, 12)));
}
async function colprofile(page, r0, r1) {
  const img = await loadImage(readFileSync(`_work/pages-ch17/p${page}.png`));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const W = img.width;
  const full = ctx.getImageData(0, 0, W, img.height).data;
  const bands = [];
  let s = -1;
  for (let c = 0; c < W; c++) {
    let ink = 0;
    for (let r = r0; r < r1; r++) {
      const i = (r * W + c) * 4;
      if (full[i] + full[i + 1] + full[i + 2] < 380) { ink++; if (ink >= 2) break; }
    }
    if (ink >= 2 && s < 0) s = c;
    if ((ink < 2 || c === W - 1) && s >= 0) { bands.push([s, c]); s = -1; }
  }
  console.log(`p${page} rows[${r0},${r1}] cols(px):`, JSON.stringify(bands));
}
await profile(228);
await profile(230);
await colprofile(228, 150, 420);
await colprofile(230, 150, 525);
