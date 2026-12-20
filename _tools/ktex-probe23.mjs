import katex from '../site/node_modules/katex/dist/katex.mjs';
const cases = [
  '\\mathbf{x} = \\theta_1\\mathbf{x}_1, \\text{với } \\theta_1 = 1 \\text{ và } \\theta_i \\ge 0',
  '\\mathcal{C}_\\alpha = \\{\\mathbf{x} \\in \\mathbf{dom}\\,f | f(\\mathbf{x}) \\le \\alpha\\}',
  '\\mathbf{A}^T\\mathbf{x} \\preceq \\mathbf{b}, \\quad \\mathbf{C}^T\\mathbf{x} = \\mathbf{d}',
  '\\nabla^2 f(\\mathbf{x}) \\succeq 0.',
  '\\text{subject to:} \\quad f_i(\\mathbf{x}) \\le 0',
  '\\begin{bmatrix} 1/x & 0 \\\\ 0 & 1/y \\end{bmatrix}',
];
for (const src of cases) {
  try {
    const h = katex.renderToString(src, { displayMode: true, throwOnError: true, strict: false });
    console.log(/katex-error|math-error/.test(h) ? 'ERRCLASS' : 'OK', '|', src.slice(0, 50));
  } catch (e) {
    console.log('THROW', '|', src.slice(0, 50), '|', e.message.split('\n')[0]);
  }
}
