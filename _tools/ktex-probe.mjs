import katex from '../site/node_modules/katex/dist/katex.mjs';

const cases = {
  precomp: 'thoả mãn',
  decomp: 'thò̉ mẫn',
  explicit: 'tho\u031B\u0309 ma\u0302\u0303n',
};
for (const [name, w] of Object.entries(cases)) {
  const src = `\\begin{aligned} \\min_{\\mathbf{B}} \\|\\mathbf{A}\\|_F \\\\ \\text{${w}: rank}(\\mathbf{B}) = k \\end{aligned} \\tag{20.20}`;
  try {
    const h = katex.renderToString(src, { displayMode: true, throwOnError: true, strict: false });
    const hasErr = /katex-error|math-error/.test(h);
    console.log(name, 'OK len=' + h.length, hasErr ? 'HAS-ERROR-CLASS' : 'clean');
  } catch (e) {
    console.log(name, 'THROW: ' + e.message.split('\n')[0]);
  }
}
