import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';

async function colprofile(page, r0, r1) {
  const img = await loadImage(readFileSync(`_work/pages-ch16/p${page}.png`));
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
await colprofile(206, 150, 750);
await colprofile(206, 815, 1230);
await colprofile(208, 150, 430);
await colprofile(209, 150, 580);
await colprofile(209, 540, 580);
await colprofile(210, 150, 480);
await colprofile(211, 150, 480);
await colprofile(211, 460, 560);
await colprofile(213, 150, 600);
await colprofile(216, 160, 430);
await colprofile(216, 540, 780);
await colprofile(220, 160, 815);
await colprofile(222, 160, 815);
