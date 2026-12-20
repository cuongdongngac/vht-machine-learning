// For every source line with <FigRef + inline markdown, verify it rendered (not literal).
import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';

const chapters = readdirSync('site').filter((d) => /^ch\d+$/.test(d));
let checked = 0, bad = 0;
for (const ch of chapters) {
  const mdFiles = readdirSync(`site/${ch}`).filter((f) => f.endsWith('.md'));
  for (const mf of mdFiles) {
    const src = readFileSync(`site/${ch}/${mf}`, 'utf8');
    const htmlPath = `site/.vitepress/dist/${ch}/${mf.replace(/\.md$/, '.html')}`;
    let html;
    try { html = readFileSync(htmlPath, 'utf8'); } catch { continue; }
    const textOnly = html.replace(/<[^>]+>/g, '');
    src.split('\n').forEach((line, i) => {
      if (!line.includes('<FigRef') || line.includes('<figure') || line.includes('</figure>')) return;
      // NOTE: paragraphs starting with `<FigRef` (or `- <FigRef`) that contain a
      // second component tag render ALL inline markdown literally (project footgun).
      // Keep max one <FigRef> pair per paragraph; split or plain-text the rest.
      const deMath = line.replace(/\$[^$]*\$/g, ''); // avoid `*` inside math
      // probes: emphasis, inline math, code span, footnote ref
      const probes = [
        ...deMath.matchAll(/\*([^*\s][^*]{1,40}?)\*/g),
        ...line.matchAll(/\$([^$]{1,60}?)\$/g),
        ...line.matchAll(/`([^`]{1,40}?)`/g),
        ...line.matchAll(/\[\^(\d+)\]/g),
      ];
      for (const m of probes) {
        checked++;
        if (textOnly.includes(m[0])) {
          console.log(`LITERAL ${ch}/${mf}:${i + 1}: ${JSON.stringify(m[0].slice(0, 60))}`);
          bad++;
        }
      }
    });
  }
}
console.log(`checked=${checked} bad=${bad} ${bad ? 'STILL BROKEN' : 'SITE CLEAN'}`);
process.exit(bad ? 1 : 0);
