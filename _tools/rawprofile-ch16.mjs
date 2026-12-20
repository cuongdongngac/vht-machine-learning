import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync } from 'node:fs';

// Raw ink-row profile: print every row-group with >=2 ink px, no min-size filter.
const img = await loadImage(readFileSync('_work/pages-ch16/p206.png'));
const c = createCanvas(img.width, img.height);
c.getContext('2d').drawImage(img, 0, 0);
const ctx = c.getContext('2d');
function profile(x0, x1, label) {
  const w = x1 - x0;
  const d = ctx.getImageData(x0, 0, w, img.height).data;
  const out = [];
  let s = -1;
  for (let r = 0; r < img.height; r++) {
    let ink = 0;
    for (let col = 0; col < w; col += 1) {
      const i = (r * w + col) * 4;
      if (d[i] + d[i + 1] + d[i + 2] < 380) ink++;
    }
    if (ink >= 2 && s < 0) s = r;
    if ((ink < 2 || r === img.height - 1) && s >= 0) { out.push([s, r, ink]); s = -1; }
  }
  console.log(label, JSON.stringify(out));
}
profile(980, 1124, 'right-strip-px:');
// full-width content map with exact px
profile(100, 1124, 'full-px:');
