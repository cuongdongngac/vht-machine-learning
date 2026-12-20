// Single-language figure catalog: scan site/ch*/*.md for <figure> blocks,
// build site/.vitepress/data/figs.json + fig-catalog.json + FIG_CATALOG.csv.
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

const rootDir = path.resolve(import.meta.dirname, '..');
const siteDir = path.join(rootDir, 'site');
const publicDir = path.join(siteDir, 'public');
const dataDir = path.join(siteDir, '.vitepress', 'data');
const catalogCsvPath = path.join(rootDir, 'FIG_CATALOG.csv');

fs.mkdirSync(dataDir, { recursive: true });

function sha256File(filePath) {
  if (!fs.existsSync(filePath)) return null;
  const buf = fs.readFileSync(filePath);
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function csvEscape(val) {
  const s = String(val ?? '');
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

function stripHtml(html) {
  return html
    .replace(/<br\s*\/?>/gi, ' ')
    .replace(/<[^>]+>/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function inferFigCodeFromId(id) {
  // fig-7-1 -> 7.1, fig-7-1a -> 7.1A
  const m = id.match(/^fig-(\d+)-(\d+)([a-zA-Z]*)$/);
  if (m) {
    return `${m[1]}.${m[2]}${m[3].toUpperCase()}`;
  }
  return id.replace(/^fig-/, '').replace(/-/g, '.');
}

const chapterDirs = fs
  .readdirSync(siteDir, { withFileTypes: true })
  .filter((d) => d.isDirectory() && /^ch\d+$/i.test(d.name))
  .map((d) => d.name)
  .sort();

const figuresByKey = {};
const catalog = [];

const figureRegex = /<figure\b([^>]*)>([\s\S]*?)<\/figure>/gi;

for (const chDir of chapterDirs) {
  const fullChDir = path.join(siteDir, chDir);
  const mdFiles = fs
    .readdirSync(fullChDir)
    .filter((f) => f.endsWith('.md'))
    .sort();

  for (const mdFile of mdFiles) {
    const fullMdPath = path.join(fullChDir, mdFile);
    const content = fs.readFileSync(fullMdPath, 'utf8');
    const slug = mdFile.replace(/\.md$/, '');
    const pageUrl = `/${chDir}/${slug}`;

    let match;
    while ((match = figureRegex.exec(content)) !== null) {
      const attrs = match[1];
      const inner = match[2];

      const idMatch = attrs.match(/\bid\s*=\s*["']([^"']+)["']/i);
      const dataFigsMatch = attrs.match(/\bdata-figs\s*=\s*["']([^"']+)["']/i);
      const imgMatch = inner.match(/<img\b[^>]*\bsrc\s*=\s*["']([^"']+)["'][^>]*>/i);
      const captionMatch = inner.match(/<figcaption\b[^>]*>([\s\S]*?)<\/figcaption>/i);

      if (!imgMatch) continue;

      const src = imgMatch[1].trim();
      const id = idMatch ? idMatch[1].trim() : path.basename(src, path.extname(src));
      const abs = path.join(publicDir, src.replace(/^\//, ''));
      const sha256 = sha256File(abs);
      const caption = captionMatch ? stripHtml(captionMatch[1]) : '';
      const figCodes = dataFigsMatch
        ? dataFigsMatch[1].trim().split(/[\s,]+/).filter(Boolean)
        : [inferFigCodeFromId(id)];

      const record = {
        id,
        chapter: chDir,
        pageUrl,
        figCodes,
        src,
        caption,
        sha256,
        missing: !sha256,
      };

      catalog.push(record);

      for (const code of figCodes) {
        const normalized = code.trim().toUpperCase();
        figuresByKey[normalized] = {
          id,
          code: code.trim(),
          chapter: chDir,
          pageUrl,
          src,
          caption,
        };
      }
    }
  }
}

const figsJson = {
  generatedAt: new Date().toISOString(),
  count: catalog.length,
  byCode: figuresByKey,
  byId: Object.fromEntries(catalog.map((c) => [c.id, c])),
};

fs.writeFileSync(path.join(dataDir, 'figs.json'), JSON.stringify(figsJson, null, 2) + '\n', 'utf8');
fs.writeFileSync(
  path.join(dataDir, 'fig-catalog.json'),
  JSON.stringify(catalog, null, 2) + '\n',
  'utf8'
);

const csvHeaders = ['ID', 'Chapter', 'Fig_Codes', 'Path', 'Page_URL', 'Caption', 'SHA256', 'Missing'];

const csvRows = [csvHeaders.join(',')];
for (const item of catalog) {
  csvRows.push(
    [
      item.id,
      item.chapter,
      item.figCodes.join(' '),
      `site/public${item.src}`,
      item.pageUrl,
      item.caption,
      item.sha256 || '',
      item.missing ? 'YES' : '',
    ]
      .map(csvEscape)
      .join(',')
  );
}

// Write UTF-8 with BOM for Excel compatibility
fs.writeFileSync(catalogCsvPath, '\uFEFF' + csvRows.join('\r\n') + '\r\n', 'utf8');

const missing = catalog.filter((c) => c.missing).length;
console.log(`[sync-figs] Synced ${catalog.length} figure(s), missing=${missing}`);
