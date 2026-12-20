// Scan built HTML for paragraphs starting with FigRef that kept literal markdown.
import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';

const dist = 'site/.vitepress/dist';
const files = [];
(function walk(d) {
  for (const f of readdirSync(d, { withFileTypes: true })) {
    const p = path.join(d, f.name);
    if (f.isDirectory()) walk(p);
    else if (f.name.endsWith('.html') && !f.name.startsWith('zz-')) files.push(p);
  }
})(dist);

let bad = 0;
for (const f of files) {
  const h = readFileSync(f, 'utf8');
  // Find fig-ref buttons followed (same paragraph) by literal markdown chars
  const re = /fig-ref-btn[^]*?Hình [\d.]+[a-z]?<!--\]-->\s*<\/button>\s*<!--teleport start-->\s*<!--teleport end-->\s*<!--\]-->([^<]{0,600})/g;
  let m;
  while ((m = re.exec(h)) !== null) {
    const tail = m[1];
    if (/(\*[^*\s][^*]*\*|\$[^$]+\$|`[^`]+`|\[\^\d+\])/.test(tail)) {
      console.log('SUSPECT', f.replace(dist, ''), JSON.stringify(tail.slice(0, 120)));
      bad++;
    }
  }
}
console.log(bad ? `FOUND ${bad} suspect(s)` : 'SITE CLEAN');
