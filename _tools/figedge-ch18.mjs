import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
async function ctxOf(src) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  return ctx;
}
async function colRange(src, y0, h, label) {
  const ctx = await ctxOf(src);
  const w = 1224;
  const d = ctx.getImageData(0, y0, w, h).data;
  let first = -1, last = -1;
  for (let c = 0; c < w; c++) {
    let ink = 0;
    for (let r = 0; r < h; r += 1) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) { ink++; if (ink >= 2) break; }
    }
    if (ink >= 2) { if (first < 0) first = c; last = c; }
  }
  console.log(label, 'first=' + first, 'last=' + last);
}
async function rowDetail(src, x0, y0, w, h, label) {
  const ctx = await ctxOf(src);
  const d = ctx.getImageData(x0, y0, w, h).data;
  const counts = [];
  for (let r = 0; r < h; r++) {
    let ink = 0;
    for (let c = 0; c < w; c++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) ink++;
    }
    counts.push(ink);
  }
  // print runs of zero/nonzero with max
  let out = [];
  let s = 0, z = counts[0] === 0;
  for (let r = 1; r <= h; r++) {
    const zz = r < h ? counts[r] === 0 : !z;
    if (zz !== z || r === h) {
      const mx = Math.max(...counts.slice(s, r));
      out.push(`${y0 + s}-${y0 + r - 1}:${z ? 0 : mx}`);
      s = r; z = zz;
    }
  }
  console.log(label, out.join(' '));
}
// fig 18.1: table cols within header band; right edge vs caption
await colRange('_work/pages-ch18/p239.png', 200, 60, 'p239 tableband');
// fig 18.1 bottom: rows across table width
await rowDetail('_work/pages-ch18/p239.png', 140, 430, 530, 120, 'p239 figbottom:');
// fig 18.1 top: rows across table width
await rowDetail('_work/pages-ch18/p239.png', 140, 135, 530, 45, 'p239 figtop:');
// fig 18.2: cols + caption gap
await colRange('_work/pages-ch18/p240.png', 160, 200, 'p240 panels:');
await rowDetail('_work/pages-ch18/p240.png', 100, 600, 1020, 130, 'p240 capgap:');
// fig 18.3: cols + caption gap
await colRange('_work/pages-ch18/p244.png', 160, 200, 'p244 panels:');
await rowDetail('_work/pages-ch18/p244.png', 100, 580, 1020, 130, 'p244 capgap:');
