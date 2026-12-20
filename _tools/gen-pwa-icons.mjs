// Generate PWA icons for Machine Learning Co Ban (single-language Vietnamese book).
// Output: site/public/icons/{icon-32.png, icon-192.png, icon-512.png, maskable-512.png, apple-touch-icon.png, icon.svg}
import { createCanvas } from '@napi-rs/canvas';
import fs from 'node:fs';
import path from 'node:path';

const outDir = path.join(import.meta.dirname, '..', 'site', 'public', 'icons');
fs.mkdirSync(outDir, { recursive: true });

const LETTER = 'M';
const WORD = 'ML CƠ BẢN';

function roundRectPath(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawIcon(size, { fullBleed = false, safeZone = false, compact = false } = {}) {
  const canvas = createCanvas(size, size);
  const ctx = canvas.getContext('2d');

  const g = ctx.createLinearGradient(0, 0, size, size);
  g.addColorStop(0, '#2563eb');
  g.addColorStop(1, '#1e3a8a');
  if (fullBleed) {
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
  } else {
    roundRectPath(ctx, 0, 0, size, size, size * 0.22);
    ctx.fillStyle = g;
    ctx.fill();
  }

  if (!compact) {
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = size * 0.022;
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.44, size * (safeZone ? 0.26 : 0.3), 0.5, 4.4);
    ctx.stroke();
    ctx.strokeStyle = 'rgba(255,255,255,0.14)';
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.44, size * (safeZone ? 0.33 : 0.38), 2.6, 6.0);
    ctx.stroke();
    ctx.restore();
  }

  const letterSize = size * (compact ? 0.62 : safeZone ? 0.4 : 0.46);
  ctx.fillStyle = '#ffffff';
  ctx.font = `800 ${letterSize}px sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(LETTER, size / 2, size * (compact ? 0.53 : 0.44));

  if (!compact) {
    ctx.font = `700 ${size * (safeZone ? 0.07 : 0.085)}px sans-serif`;
    ctx.fillStyle = 'rgba(255,255,255,0.92)';
    ctx.fillText(WORD, size / 2, size * (safeZone ? 0.72 : 0.76));
  }

  return canvas.toBuffer('image/png');
}

const targets = [
  ['icon-32.png', 32, { compact: true }],
  ['icon-192.png', 192, {}],
  ['icon-512.png', 512, {}],
  ['maskable-512.png', 512, { fullBleed: true, safeZone: true }],
  ['apple-touch-icon.png', 180, { fullBleed: true }],
];

for (const [name, size, opts] of targets) {
  const buf = drawIcon(size, opts);
  fs.writeFileSync(path.join(outDir, name), buf);
  console.log(`wrote icons/${name} (${buf.length} bytes)`);
}

const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#2563eb"/>
      <stop offset="100%" stop-color="#1e3a8a"/>
    </linearGradient>
  </defs>
  <rect width="512" height="512" rx="112" fill="url(#bg)"/>
  <circle cx="256" cy="225" r="154" fill="none" stroke="rgba(255,255,255,0.22)" stroke-width="11" stroke-dasharray="600 370" stroke-linecap="round"/>
  <circle cx="256" cy="225" r="194" fill="none" stroke="rgba(255,255,255,0.14)" stroke-width="11" stroke-dasharray="660 560" stroke-dashoffset="-250" stroke-linecap="round"/>
  <text x="256" y="238" text-anchor="middle" dominant-baseline="central" fill="#ffffff" font-family="system-ui, -apple-system, sans-serif" font-size="235" font-weight="800">M</text>
  <text x="256" y="390" text-anchor="middle" dominant-baseline="central" fill="rgba(255,255,255,0.92)" font-family="system-ui, -apple-system, sans-serif" font-size="44" font-weight="700">ML CƠ BẢN</text>
</svg>
`;
fs.writeFileSync(path.join(outDir, 'icon.svg'), svg, 'utf8');
console.log(`wrote icons/icon.svg (${svg.length} bytes)`);
