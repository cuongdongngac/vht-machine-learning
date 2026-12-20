// Verify that EN reformatting only adds markdown presentation (bold, lists,
// line splits) without changing the original English wording.
// Usage (run from repo root):
//   node _tools/verify-en-format.mjs --save site/ch00/file.md  # write baseline
//   node _tools/verify-en-format.mjs site/ch00/file.md          # compare now vs baseline
// Baseline: _work/.en-baseline-<slug>.json (temp, gitignored, delete after rollout).
import fs from 'node:fs';
import path from 'node:path';

function wordsOf(block) {
  return block
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/^\s{0,3}\d+\.\s+/gm, ' ')
    .replace(/^\s{0,3}[-*+]\s+/gm, ' ')
    .replace(/^\s*>\s?/gm, ' ')
    .replace(/(\*\*|__|`{1,3}|\*|_)/g, '')
    .replace(/#{1,6}\s*/g, '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .split(/\s+/)
    .filter(Boolean);
}

function enBlocksOf(mdPath) {
  const txt = fs.readFileSync(mdPath, 'utf8');
  return [...txt.matchAll(/<template #en>([\s\S]*?)<\/template>/g)].map((m) =>
    wordsOf(m[1])
  );
}

const args = process.argv.slice(2);
const save = args.includes('--save');
const mdPath = args.find((a) => !a.startsWith('--'));
if (!mdPath) throw new Error('Missing markdown path');

const slug = path.basename(mdPath, '.md');
const basePath = path.join(import.meta.dirname, '..', '_work', `.en-baseline-${slug}.json`);
const now = enBlocksOf(mdPath);

if (save) {
  fs.writeFileSync(basePath, JSON.stringify(now), 'utf8');
  console.log(`Saved baseline for ${now.length} EN blocks -> ${basePath}`);
  process.exit(0);
}

if (!fs.existsSync(basePath)) throw new Error(`No baseline: ${basePath}`);
const base = JSON.parse(fs.readFileSync(basePath, 'utf8'));
if (base.length !== now.length) {
  console.error(`BLOCK COUNT CHANGED: ${base.length} -> ${now.length}`);
  process.exit(1);
}

let bad = 0;
for (let i = 0; i < base.length; i++) {
  const a = base[i].join(' ');
  const b = now[i].join(' ');
  if (a !== b) {
    bad++;
    console.error(`--- EN block #${i + 1} wording changed ---`);
    const aw = base[i];
    const bw = now[i];
    const n = Math.min(aw.length, bw.length);
    let k = 0;
    while (k < n && aw[k] === bw[k]) k++;
    console.error(`  base[${aw.length}]: ...${aw.slice(Math.max(0, k - 4), k + 6).join(' ')}...`);
    console.error(`  now [${bw.length}]: ...${bw.slice(Math.max(0, k - 4), k + 6).join(' ')}...`);
  }
}
if (bad) {
  console.error(`FAILED: ${bad}/${base.length} EN blocks changed wording.`);
  process.exit(1);
}
console.log(`OK: all ${base.length} EN blocks keep exact wording (formatting only).`);
