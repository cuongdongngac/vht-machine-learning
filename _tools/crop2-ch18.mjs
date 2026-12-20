import { createCanvas, loadImage } from '@napi-rs/canvas';
import { readFileSync, writeFileSync } from 'node:fs';
const img = await loadImage(readFileSync('_work/pages-ch18/p245.png'));
console.log('page size:', img.width, img.height);
const c = createCanvas(1500, 700);
const x = c.getContext('2d');
x.fillStyle = '#fff'; x.fillRect(0, 0, 1500, 700);
x.imageSmoothingEnabled = false;
// for-loop body lines, 1.5x
x.drawImage(img, 90, 445, 900, 130, 0, 10, 1350, 195);
// refresh def + tocsr lines full width, 1.2x
x.drawImage(img, 90, 875, 1150, 120, 0, 220, 1380, 144);
// pred def + docstring, 1.5x
x.drawImage(img, 90, 1005, 900, 120, 0, 390, 1350, 180);
writeFileSync('_work/ch18-codezoom.png', await c.encode('png'));
console.log('ok');
