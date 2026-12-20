import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';
async function whites(src, y0, y1, x0, x1, label) {
  const img = await loadImage(readFileSync(src));
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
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
  for (const c of white) { if (c > p + 1) { if (s >= 0 && p - s + 1 >= 8) rs.push([s, p, p - s + 1]); s = c; } p = c; }
  if (s >= 0 && p - s + 1 >= 8) rs.push([s, p, p - s + 1]);
  console.log(label, JSON.stringify(rs));
}
const P252 = '_work/pages-ch19/p252.png';
await whites(P252, 1120, 1131, 400, 760, 'lr  :');
await whites(P252, 1142, 1152, 400, 700, 'maxi:');
await whites(P252, 1164, 1175, 400, 760, 'pe  :');
await whites(P252, 1229, 1240, 400, 720, 'nrat:');
await whites(P252, 1295, 1304, 480, 760, 'b   :');
