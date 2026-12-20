// Single-language site checks:
// 1. every catalog image exists,
// 2. every <FigRef> matches figs.json,
// 3. LaTeX $/$$ balance and \begin/\end matching,
// 4. PWA resources exist in site/.vitepress/dist/.
import fs from 'node:fs';
import path from 'node:path';

const rootDir = path.resolve(import.meta.dirname, '..');
const siteDir = path.join(rootDir, 'site');
const publicDir = path.join(siteDir, 'public');
const distDir = path.join(siteDir, '.vitepress', 'dist');
const figsJsonPath = path.join(siteDir, '.vitepress', 'data', 'figs.json');

const errors = [];
const warnings = [];

if (!fs.existsSync(figsJsonPath)) {
  errors.push('Missing site/.vitepress/data/figs.json — run sync-figs first.');
}

const figsData = fs.existsSync(figsJsonPath)
  ? JSON.parse(fs.readFileSync(figsJsonPath, 'utf8'))
  : { byCode: {}, byId: {} };

// 1. Check all catalog images exist
for (const [id, fig] of Object.entries(figsData.byId || {})) {
  const abs = path.join(publicDir, fig.src.replace(/^\//, ''));
  if (!fs.existsSync(abs)) {
    errors.push(`[Image Missing] ${id}: ${fig.src}`);
  }
}

function stripFencedCode(md) {
  return md.replace(/```[\s\S]*?```/g, (m) => m.replace(/[^\n]/g, ' '));
}

function stripInlineCode(md) {
  return md.replace(/`[^`\n]+`/g, (m) => ' '.repeat(m.length));
}

const chapterDirs = fs
  .readdirSync(siteDir, { withFileTypes: true })
  .filter((d) => d.isDirectory() && /^ch\d+$/i.test(d.name))
  .map((d) => d.name)
  .sort();

let checkedFiles = 0;
let totalFigRefs = 0;

for (const chDir of chapterDirs) {
  const fullChDir = path.join(siteDir, chDir);
  const mdFiles = fs
    .readdirSync(fullChDir)
    .filter((f) => f.endsWith('.md'))
    .sort();

  for (const mdFile of mdFiles) {
    checkedFiles++;
    const relPath = `${chDir}/${mdFile}`;
    const raw = fs.readFileSync(path.join(fullChDir, mdFile), 'utf8');
    const noCode = stripInlineCode(stripFencedCode(raw));

    // 2. Check <FigRef figs="..."> matches figs.json
    const figRefRegex = /<FigRef\b[^>]*\bfigs\s*=\s*["']([^"']+)["'][^>]*>/gi;
    let m;
    while ((m = figRefRegex.exec(noCode)) !== null) {
      totalFigRefs++;
      const codes = m[1].trim().split(/[\s,]+/).filter(Boolean);
      for (const code of codes) {
        const key = code.toUpperCase();
        if (!figsData.byCode[key]) {
          errors.push(`[FigRef Unknown] ${relPath}: figs="${code}" not found in figs.json`);
        }
      }
    }

    // 3. Check LaTeX $$ balance and \begin / \end matching
    const displayMathDelims = (noCode.match(/(?<!\\)\$\$/g) || []).length;
    if (displayMathDelims % 2 !== 0) {
      errors.push(`[Math $$ Unbalanced] ${relPath}: found ${displayMathDelims} "$$" delimiters`);
    }

    const noDisplayMath = noCode.replace(/(?<!\\)\$\$[\s\S]*?(?<!\\)\$\$/g, '');
    const inlineMathDelims = (noDisplayMath.match(/(?<!\\)\$/g) || []).length;
    if (inlineMathDelims % 2 !== 0) {
      warnings.push(
        `[Math $ Unbalanced] ${relPath}: found ${inlineMathDelims} unescaped "$" (check if currency needs \\$)`
      );
    }

    const beginEnvs = [...noCode.matchAll(/\\begin\{([^}]+)\}/g)].map((x) => x[1]);
    const endEnvs = [...noCode.matchAll(/\\end\{([^}]+)\}/g)].map((x) => x[1]);
    if (beginEnvs.length !== endEnvs.length) {
      errors.push(
        `[LaTeX Env Mismatch] ${relPath}: \\begin=${beginEnvs.length}, \\end=${endEnvs.length}`
      );
    }
  }
}

// 4. Check required PWA assets exist in dist (if built) and public
const requiredPwaAssets = [
  'manifest.webmanifest',
  'sw.js',
  'offline.html',
  'icons/icon-32.png',
  'icons/icon-192.png',
  'icons/icon-512.png',
  'icons/maskable-512.png',
  'icons/apple-touch-icon.png',
  'icons/icon.svg',
];

for (const rel of requiredPwaAssets) {
  if (!fs.existsSync(path.join(publicDir, rel))) {
    errors.push(`[PWA Public Missing] site/public/${rel}`);
  }
  if (fs.existsSync(distDir) && !fs.existsSync(path.join(distDir, rel))) {
    errors.push(`[PWA Dist Missing] site/.vitepress/dist/${rel}`);
  }
}

console.log(
  `[check-site] Checked ${checkedFiles} chapter file(s), ${totalFigRefs} <FigRef> reference(s), ${Object.keys(figsData.byId || {}).length} figure(s), ${requiredPwaAssets.length} PWA asset(s).`
);

if (warnings.length) {
  console.warn('\nWarnings:');
  for (const w of warnings) console.warn('  WARN:', w);
}

if (errors.length) {
  console.error('\nErrors:');
  for (const e of errors) console.error('  ERROR:', e);
  process.exit(1);
}

console.log('[check-site] ALL CHECKS PASSED.');
