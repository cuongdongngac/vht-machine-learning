import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';

async function profile(page) {
  const img = await loadImage(readFileSync(`_work/pages-ch16/p${page}.png`));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const W = img.width; const H = img.height;
  const full = ctx.getImageData(0, 0, W, H).data;
  const inkAt = (r, c) => {
    const i = (r * W + c) * 4;
    return full[i] + full[i + 1] + full[i + 2] < 380 ? 1 : 0;
  };
  // row bands over content width (full sampling, threshold >=2)
  const rows = [];
  let s = -1;
  for (let r = 0; r < H; r++) {
    let ink = 0;
    for (let c = 60; c < W - 20; c++) { ink += inkAt(r, c); if (ink >= 2) break; }
    if (ink >= 2 && s < 0) s = r;
    if ((ink < 2 || r === H - 1) && s >= 0) { rows.push([s, r]); s = -1; }
  }
  console.log(`p${page} rows(px):`, JSON.stringify(rows));
}
for (const p of [208, 209, 210, 211, 213, 216, 220, 222]) await profile(p);
