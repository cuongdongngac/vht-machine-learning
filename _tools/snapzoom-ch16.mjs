import { createCanvas, loadImage } from '@napi-rs/canvas';
import { writeFileSync, readFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/snap-ch16.png'));
const c = createCanvas(600, 120);
const ctx = c.getContext('2d');
ctx.imageSmoothingEnabled = false;
ctx.drawImage(img, 0, 300, 400, 60, 0, 0, 600, 90);
writeFileSync('_work/snap-ch16-odot.png', c.toBuffer('image/png'));
console.log('ok');
