import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch19/p252.png'));
const ctx = createCanvas(img.width, img.height).getContext('2d');
ctx.drawImage(img, 0, 0);
function whites(y0, y1, x0, x1, label) {
  const w = x1 - x0, h = y1 - y0 + 1;
  const d = ctx.getImageData(x0, y0, w, h).data;
  const white = [];
  for (let c = 0; c < w; c++) {
    let allwhite = true;
    for (let r = 0; r < h; r++) {
      const i = (r * w + c) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 500) { allwhite = false; break; }
    }
    if (allwhite) white.push(x0 + c);
  }
  const rs = [];
  let s = -1, p = -2;
  for (const c of white) { if (c > p + 1) { if (s >= 0 && p - s + 1 >= 3) rs.push([s, p, p - s + 1]); s = c; } p = c; }
  if (s >= 0 && p - s + 1 >= 3) rs.push([s, p, p - s + 1]);
  console.log(label, JSON.stringify(rs));
}
whites(1054, 1062, 280, 700, 'Yline :');
whites(1098, 1106, 280, 700, 'lamline:');
