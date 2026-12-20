import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync, writeFileSync } from 'node:fs';
async function strip(src, dst, x0, y0, w, h, scale) {
  const img = await loadImage(readFileSync(src));
  const c = createCanvas(Math.round(w * scale), Math.round(h * scale));
  const x = c.getContext('2d');
  x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height);
  x.imageSmoothingEnabled = false;
  x.drawImage(img, x0, y0, w, h, 0, 0, c.width, c.height);
  writeFileSync(dst, await c.encode('png'));
  console.log('ok', dst);
}
await strip('_work/pages-ch19/p252.png', '_work/e-eq1914c.png', 180, 490, 740, 80, 1.8);
await strip('_work/pages-ch19/p251.png', '_work/e-lead251c.png', 140, 1035, 500, 45, 1.8);
// fig 19.1 profiling: row bands y100-580, col range of figure
{
  const img = await loadImage(readFileSync('_work/pages-ch19/p249.png'));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const T = 600;
  const d = ctx.getImageData(60, 100, 1100, 500).data;
  const out = [];
  let s = -1;
  for (let r = 0; r < 500; r++) {
    let ink = 0;
    for (let c = 0; c < 1100; c++) {
      const i = (r * 1100 + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < T) { ink++; if (ink >= 3) break; }
    }
    if (ink >= 3 && s < 0) s = r;
    if ((ink < 3 || r === 499) && s >= 0) { out.push([s + 100, r + 100]); s = -1; }
  }
  console.log('p249 rows:', JSON.stringify(out));
}
