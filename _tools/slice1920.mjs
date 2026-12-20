import { readFileSync, writeFileSync } from 'node:fs';
const t = readFileSync('_work/text/book-full.txt', 'utf8').split('\n');
function slice(a, b, out) {
  const idx = [];
  t.forEach((l, i) => { const m = l.match(/PAGE (\d+)/); if (m) idx.push([+m[1], i]); });
  const s = idx.find(([p]) => p === a)[1];
  const e = idx.find(([p]) => p === b + 1)[1];
  writeFileSync(out, t.slice(s, e).join('\n'));
  console.log('ok', out, e - s, 'lines');
}
slice(248, 257, '_work/text/ch19-raw.txt');
slice(258, 265, '_work/text/ch20-raw.txt');
