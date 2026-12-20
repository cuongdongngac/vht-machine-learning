import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
async function rowcounts(src, x0, y0, w, h, label) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(x0, y0, w, h).data;
  const rows = [];
  for (let r = 0; r < h; r++) {
    let ink = 0;
    for (let c = 0; c < w; c++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) ink++;
    }
    rows.push(ink);
  }
  // compress: print y:count only when count changes across 0/nonzero boundary runs
  let out = [];
  let runStart = 0, prevZero = rows[0] === 0;
  for (let r = 1; r <= h; r++) {
    const z = r < h ? rows[r] === 0 : !prevZero;
    if (z !== prevZero || r === h) {
      const max = Math.max(...rows.slice(runStart, r));
      out.push(`${y0 + runStart}-${y0 + r - 1}:${prevZero ? 0 : 'ink(max' + max + ')'}`);
      runStart = r; prevZero = z;
    }
  }
  console.log(label, out.join(' '));
}
await rowcounts('_work/pages-ch18/p239.png', 90, 300, 560, 150, 'p239 table-only x90-650 y300-450:');
await rowcounts('_work/pages-ch18/p239.png', 660, 300, 400, 150, 'p239 caption-only x660-1060 y300-450:');
await rowcounts('_work/pages-ch18/p240.png', 90, 400, 1000, 120, 'p240 y400-520:');
await rowcounts('_work/pages-ch18/p244.png', 90, 430, 1000, 120, 'p244 y430-550:');
