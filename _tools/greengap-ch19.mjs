import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
async function scan(src, yA, yB, label) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const x0 = 150, w = 950, H = yB - yA;
  const d0 = ctx.getImageData(x0, yA, w, H).data;
  const bands = [];
  let s = -1;
  for (let r = 0; r < H; r++) {
    let ink = 0;
    for (let c = 0; c < w; c += 2) {
      const i = (r * w + c) * 4;
      if (d0[i] + d0[i + 1] + d0[i + 2] < 600) { ink++; if (ink >= 4) break; }
    }
    if (ink >= 4 && s < 0) s = r;
    if ((ink < 4 || r === H - 1) && s >= 0) { bands.push([s + yA, r + yA]); s = -1; }
  }
  for (const [y0, y1] of bands) {
    const h = y1 - y0 + 1;
    const d = ctx.getImageData(x0, y0, w, h).data;
    // green runs
    const gr = [];
    let gs = -1, gp = -2;
    for (let c = 0; c < w; c++) {
      let g = false;
      for (let r = 0; r < h; r++) {
        const i = (r * w + c) * 4;
        if (d[i + 1] > 100 && d[i + 1] - d[i] > 40 && d[i + 1] - d[i + 2] > 40) { g = true; break; }
      }
      if (g) { if (gs < 0) gs = c; gp = c; }
      else { if (gs >= 0) { gr.push([gs + x0, gp + x0]); gs = -1; } }
    }
    if (gs >= 0) gr.push([gs + x0, gp + x0]);
    if (!gr.length) continue;
    // white run immediately before first green run
    const gx = gr[0][0];
    const dd = ctx.getImageData(x0, y0, w, h).data;
    let ws = -1;
    for (let c = gx - x0 - 1; c >= 0; c--) {
      let allwhite = true;
      for (let r = 0; r < h; r++) {
        const i = (r * w + c) * 4;
        if (dd[i] + dd[i + 1] + dd[i + 2] < 500) { allwhite = false; break; }
      }
      if (allwhite) ws = c; else break;
    }
    const gapw = ws < 0 ? 0 : gx - x0 - ws;
    console.log(`${label} y${y0}-${y1} green@${gr[0][0]} pregap=${gapw}px firstgreen-run=${JSON.stringify(gr[0])}`);
  }
}
await scan('_work/pages-ch19/p253.png', 700, 1000, 'p253');
await scan('_work/pages-ch19/p254.png', 130, 470, 'p254');
