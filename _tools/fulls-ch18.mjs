import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync, writeFileSync } from 'node:fs';
for (const p of [238, 239, 240, 243, 244]) {
  const img = await loadImage(readFileSync(`_work/pages-ch18/p${p}.png`));
  const s = 0.55;
  const c = createCanvas(Math.round(img.width * s), Math.round(img.height * s));
  const x = c.getContext('2d');
  x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height);
  x.drawImage(img, 0, 0, c.width, c.height);
  writeFileSync(`_work/ch18-p${p}-full.png`, await c.encode('png'));
  console.log('ok', p);
}
