import { readFileSync } from 'node:fs';
const b = readFileSync('site/index.md');
const lines = b.toString('utf8').split('\n');
const line = lines[81];
console.log(JSON.stringify(line));
console.log(Buffer.from(line, 'utf8').toString('hex'));
