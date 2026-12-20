import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
async function leftEdge(src, yA, yB, label) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const x0 = 150, w = 400, H = yB - yA;
  const d = ctx.getImageData(x0, yA, w, H).data;
  // per-row first ink
  const rows = [];
  for (let r = 0; r < H; r++) {
    let fx = -1;
    for (let c = 0; c < w; c++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 400) { fx = x0 + c; break; }
    }
    rows.push(fx);
  }
  // group consecutive rows with similar fx (tolerance 6) into line bands
  const bands = [];
  let s = 0;
  for (let r = 1; r <= H; r++) {
    if (r === H || rows[r] < 0 || Math.abs(rows[r] - rows[s]) > 6) {
      if (rows[s] >= 0) {
        const seg = rows.slice(s, r).filter((x) => x >= 0);
        const med = seg.sort((a, b) => a - b)[Math.floor(seg.length / 2)];
        bands.push([s + yA, r - 1 + yA, med]);
      }
      s = r;
    }
  }
  console.log('=== ' + label + ' ===');
  for (const [a, b, m] of bands) console.log(`y${a}-${b} x=${m}`);
}
await leftEdge('_work/pages-ch19/p254.png', 690, 1060, 'p254 data block');
await leftEdge('_work/pages-ch19/p252.png', 990, 1050, 'p252 def+cont');
await leftEdge('_work/pages-ch19/p253.png', 1320, 1380, 'p253 print+cont');
