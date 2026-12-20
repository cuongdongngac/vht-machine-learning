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
await strip('_work/pages-ch19/p253.png', '_work/e-code10.png', 60, 1310, 1100, 130, 1.15);
await strip('_work/pages-ch19/p254.png', '_work/e-code11.png', 60, 1030, 1100, 280, 1.15);
// spacing measurement on p252 __init__ lines: find '=' and '#' x per line band
{
  const img = await loadImage(readFileSync('_work/pages-ch19/p252.png'));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  // line bands: scan rows y860-1300 for bands (3+ ink cols)
  const x0 = 150, w = 930;
  const d0 = ctx.getImageData(x0, 830, w, 480).data;
  const bands = [];
  let s = -1;
  for (let r = 0; r < 480; r++) {
    let ink = 0;
    for (let c = 0; c < w; c += 2) {
      const i = (r * w + c) * 4;
      if (d0[i] + d0[i + 1] + d0[i + 2] < 600) { ink++; if (ink >= 4) break; }
    }
    if (ink >= 4 && s < 0) s = r;
    if ((ink < 4 || r === 479) && s >= 0) { bands.push([s + 830, r + 830]); s = -1; }
  }
  console.log('bands:', JSON.stringify(bands));
  for (const [y0, y1] of bands) {
    const h = y1 - y0 + 1;
    const d = ctx.getImageData(x0, y0, w, h).data;
    // first ink x (indent), '=' runs (dark, wide-ish), green '#' x
    let first = -1;
    const eq = [];
    let hash = -1;
    for (let c = 0; c < w; c++) {
      let dark = 0, green = 0, mid = 0;
      for (let r = 0; r < h; r++) {
        const i = (r * w + c) * 4;
        const R = d[i], G = d[i + 1], B = d[i + 2];
        if (R + G + B < 500) { dark++; if (first < 0) first = x0 + c; }
        if (G > 100 && G - R > 40 && G - B > 40) green++;
      }
      if (dark >= 2 && dark <= 7) mid++;
      else { if (mid >= 5 && mid <= 10) eq.push(x0 + c - mid); mid = 0; }
      if (green >= 3 && hash < 0) hash = x0 + c;
    }
    console.log(`y${y0}-${y1} first=${first} eq~${JSON.stringify(eq.slice(0, 4))} green#=${hash}`);
  }
}
