import fs from 'node:fs';
import path from 'node:path';

const rootDir = path.resolve(import.meta.dirname, '..');
const fullText = fs.readFileSync(path.join(rootDir, '_work', 'text', 'book-full.txt'), 'utf8');
const outDir = path.join(rootDir, '_work', 'chapters');
fs.mkdirSync(outDir, { recursive: true });

const markers = [
  { id: 'ch00', slug: 'build-systems-that-act', start: '[H1] Introduction: Build Systems That Act' },
  { id: 'ch01', slug: 'the-agentic-shift', start: '[H1] Chapter 1: The Agentic Shift:' },
  { id: 'ch02', slug: 'what-an-ai-agent-actually-is', start: '[H1] Chapter 2: What an AI Agent Actually Is' },
  { id: 'ch03', slug: 'quickstart-build', start: '[H1] Chapter 3: The Quickstart Build:' },
  { id: 'ch04', slug: 'use-case-selection', start: '[H1] Chapter 4: Use-Case Selection:' },
  { id: 'ch05', slug: 'instructions-that-hold', start: '[H1] Chapter 5: Instructions That Hold:' },
  { id: 'ch06', slug: 'planning', start: '[H1] Chapter 6: Planning:' },
  { id: 'ch07', slug: 'tools', start: '[H1] Chapter 7: Tools:' },
  { id: 'ch08', slug: 'memory', start: '[H1] Chapter 8: Memory:' },
  { id: 'ch09', slug: 'retrieval-rag', start: '[H1] Chapter 9: Retrieval:' },
  { id: 'ch10', slug: 'workflows-vs-agents', start: '[H1] Chapter 10: Workflows vs Agents:' },
  { id: 'ch11', slug: 'multi-agent-systems', start: '[H1] Chapter 11: Multi-Agent Systems:' },
  { id: 'ch12', slug: 'guardrails', start: '[H1] Chapter 12: Guardrails:' },
  { id: 'ch13', slug: 'evaluation', start: '[H1] Chapter 13: Evaluation:' },
  { id: 'ch14', slug: 'observability', start: '[H1] Chapter 14: Observability:' },
  { id: 'ch15', slug: 'security-privacy-compliance', start: '[H1] Chapter 15: Security, Privacy, and Compliance' },
  { id: 'ch16', slug: 'architecture-patterns', start: '[H1] Chapter 16: Architecture Patterns for Production' },
  { id: 'ch17', slug: 'cost-and-performance', start: '[H1] Chapter 17: Cost + Performance:' },
  { id: 'ch18', slug: 'deployment-playbook', start: '[H1] Chapter 18: Deployment Playbook' },
  { id: 'ch19', slug: 'the-operators-advantage', start: '[H1] Conclusion: The Operator’s Advantage' },
];

const indices = markers.map((m) => {
  const idx = fullText.indexOf(m.start);
  if (idx === -1) {
    throw new Error(`Could not find marker for ${m.id}: ${m.start}`);
  }
  return { ...m, idx };
});

for (let i = 0; i < indices.length; i++) {
  const cur = indices[i];
  const end = i + 1 < indices.length ? indices[i + 1].idx : fullText.length;
  let slice = fullText.slice(cur.idx, end).trim();
  // Trim trailing book review/QR note on ch19
  if (cur.id === 'ch19') {
    const endMarker = slice.indexOf('[H2] You’ve reached the end of the book.');
    if (endMarker !== -1) {
      slice = slice.slice(0, endMarker).trim();
    }
  }
  const outPath = path.join(outDir, `${cur.id}.txt`);
  fs.writeFileSync(outPath, slice + '\n', 'utf8');
  const lineCount = slice.split('\n').length;
  console.log(`${cur.id} (${cur.slug}): ${lineCount} lines, ${slice.length} chars`);
}
