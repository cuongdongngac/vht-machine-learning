// Minimal offline KaTeX plugin for markdown-it (Vue-safe plain-span output).
//
// Why custom instead of a published plugin:
// - markdown-it-katex bundles its own old KaTeX copy that rejects \tag (equation
//   numbers silently degrade to raw text).
// - markdown-it-texmath emits <eq>/<eqn> custom tags, which Vue template
//   compilation drops (renders as empty comments).
//
// Supports $...$ inline and $$...$$ display (single- or multi-line).
// Display equation numbers via \tag{...} (needs KaTeX >= 0.10, we pin ^0.16).
import katex from 'katex';
import type MarkdownIt from 'markdown-it';

// Rule logic adapted from markdown-it-katex (MIT) by Runar Berg et al.
function isValidDelim(state: any, pos: number) {
  const max = state.posMax;
  let canOpen = true;
  let canClose = true;
  const prevChar = pos > 0 ? state.src.charCodeAt(pos - 1) : -1;
  const nextChar = pos + 1 <= max ? state.src.charCodeAt(pos + 1) : -1;

  if (
    prevChar === 0x20 ||
    prevChar === 0x09 ||
    (nextChar >= 0x30 && nextChar <= 0x39)
  ) {
    canClose = false;
  }
  if (nextChar === 0x20 || nextChar === 0x09) {
    canOpen = false;
  }
  return { canOpen, canClose };
}

function mathInline(state: any, silent: boolean) {
  if (state.src[state.pos] !== '$') return false;
  // Leave $$...$$ to the block rule (or literal if mid-paragraph).
  if (state.src[state.pos + 1] === '$') return false;

  const res = isValidDelim(state, state.pos);
  if (!res.canOpen) {
    if (!silent) state.pending += '$';
    state.pos += 1;
    return true;
  }

  const start = state.pos + 1;
  let match = start;
  while ((match = state.src.indexOf('$', match)) !== -1) {
    let pos = match - 1;
    while (state.src[pos] === '\\') pos -= 1;
    if ((match - pos) % 2 === 1) break;
    match += 1;
  }

  if (match === -1) {
    if (!silent) state.pending += '$';
    state.pos = start;
    return true;
  }
  if (match - start === 0) {
    if (!silent) state.pending += '$$';
    state.pos = start + 1;
    return true;
  }

  const closeRes = isValidDelim(state, match);
  // Reject when the closer is actually a $$ opener.
  if (!closeRes.canClose || state.src[match + 1] === '$') {
    if (!silent) state.pending += '$';
    state.pos = start;
    return true;
  }

  if (!silent) {
    const token = state.push('math_inline', 'math', 0);
    token.markup = '$';
    token.content = state.src.slice(start, match);
  }
  state.pos = match + 1;
  return true;
}

function mathBlock(state: any, start: number, end: number, silent: boolean) {
  let pos = state.bMarks[start] + state.tShift[start];
  let max = state.eMarks[start];
  if (pos + 2 > max) return false;
  if (state.src.slice(pos, pos + 2) !== '$$') return false;

  pos += 2;
  const firstLine = state.src.slice(pos, max);
  if (silent) return true;

  let found = false;
  let lastLine = '';
  let next = start;
  let content = '';
  if (firstLine.trim().slice(-2) === '$$') {
    content = firstLine.trim().slice(0, -2);
    found = true;
  }
  while (!found) {
    next += 1;
    if (next >= end) break;
    pos = state.bMarks[next] + state.tShift[next];
    max = state.eMarks[next];
    if (pos < max && state.tShift[next] < state.blkIndent) break;
    if (state.src.slice(pos, max).trim().slice(-2) === '$$') {
      const lastPos = state.src.slice(0, max).lastIndexOf('$$');
      lastLine = state.src.slice(pos, lastPos);
      found = true;
    }
  }
  if (!found) return false;

  state.line = next + 1;
  const token = state.push('math_block', 'math', 0);
  token.block = true;
  token.content =
    (content.trim() ? content + '\n' : '') +
    state.getLines(start + 1, next, state.tShift[start], true) +
    (lastLine.trim() ? lastLine : '');
  token.map = [start, state.line];
  token.markup = '$$';
  return true;
}

function escapeHtml(s: string) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

export function mathKatex(md: MarkdownIt) {
  md.inline.ruler.after('escape', 'math_inline', mathInline);
  md.block.ruler.after('blockquote', 'math_block', mathBlock, {
    alt: ['paragraph', 'reference', 'blockquote', 'list'],
  });
  md.renderer.rules.math_inline = (tokens, idx) => {
    try {
      return katex.renderToString(tokens[idx].content, {
        displayMode: false,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return `<span class="math-error"><code>${escapeHtml(tokens[idx].content)}</code></span>`;
    }
  };
  md.renderer.rules.math_block = (tokens, idx) => {
    try {
      return (
        katex.renderToString(tokens[idx].content, {
          displayMode: true,
          throwOnError: false,
          strict: false,
        }) + '\n'
      );
    } catch {
      return `<p class="math-error"><code>${escapeHtml(tokens[idx].content)}</code></p>\n`;
    }
  };
}
