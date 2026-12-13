import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { build } from 'esbuild';

const root = resolve(import.meta.dirname, '..');
const syntaxRealPath = resolve(root, 'src/lib/syntax.ts');

/** Bundle SyntaxCode and Markdown with a counting wrapper around ../lib/syntax.ts so tests can assert exact highlightedLines call counts. */
const bundleResult = await build({
  stdin: {
    contents: `
      import React from 'react';
      import { renderToStaticMarkup } from 'react-dom/server';
      import { SyntaxCode, loadHighlighter, STREAMING_HIGHLIGHT_LIMIT, SYNTAX_CHUNK_LINES } from './src/components/SyntaxCode.tsx';
      import { Markdown } from './src/components/Markdown.tsx';
      import * as realSyntax from 'real-syntax-module';
      export { loadHighlighter, STREAMING_HIGHLIGHT_LIMIT, SYNTAX_CHUNK_LINES };
      export const realHighlightedLines = realSyntax.highlightedLines;
      export const getCalls = () => globalThis.__syntaxCalls;
      export const resetCalls = () => { globalThis.__syntaxCalls = []; };
      export const renderSyntax = (props) => renderToStaticMarkup(React.createElement(SyntaxCode, props));
      export const renderMarkdown = (props) => renderToStaticMarkup(React.createElement(Markdown, props));
    `,
    resolveDir: root,
    loader: 'ts',
  },
  bundle: true,
  platform: 'node',
  format: 'esm',
  jsx: 'automatic',
  write: false,
  logLevel: 'silent',
  external: ['katex', 'katex/dist/katex.min.css', 'react', 'react-dom', 'react-dom/server', 'react/jsx-runtime'],
  plugins: [
    {
      name: 'spy-syntax',
      setup(b) {
        b.onResolve({ filter: /^real-syntax-module$/ }, () => ({ path: syntaxRealPath }));
        b.onResolve({ filter: /^\.\.\/lib\/syntax$/ }, (args) => {
          if (args.importer.endsWith('SyntaxCode.tsx')) {
            return { path: 'spy-syntax-wrapper', namespace: 'spy-syntax' };
          }
          return null;
        });
        b.onLoad({ filter: /.*/, namespace: 'spy-syntax' }, () => ({
          contents: `
            import * as real from 'real-syntax-module';
            export * from 'real-syntax-module';
            export function highlightedLines(text, language) {
              (globalThis.__syntaxCalls ??= []).push({ length: text.length, language });
              return real.highlightedLines(text, language);
            }
          `,
          resolveDir: root,
          loader: 'js',
        }));
      },
    },
  ],
});

const tmpDir = mkdtempSync(resolve(root, 'node_modules', '.streaming-syntax-'));
const modPath = resolve(tmpDir, 'bundle.mjs');
writeFileSync(modPath, bundleResult.outputFiles[0].text);
after(() => { rmSync(tmpDir, { recursive: true, force: true }); });

const mod = await import(`file://${modPath.replaceAll('\\', '/')}`);
await mod.loadHighlighter();

function makeTsBlock(minChars) {
  const unit = 'export function computeValue(count: number): string { const msg = "hello"; return msg + count; }\n';
  const reps = Math.ceil(minChars / unit.length);
  return unit.repeat(reps);
}

test('SyntaxCode highlights live up to 4096 chars, skips highlightedLines above 4096 while streaming, and highlights once when streaming stops', () => {
  mod.resetCalls();

  const smallCode = 'const x: number = 42;\nexport const greeting = "hello";';
  assert.ok(smallCode.length <= mod.STREAMING_HIGHLIGHT_LIMIT);
  const smallHtml = mod.renderSyntax({ text: smallCode, language: 'typescript', isStreaming: true });
  assert.equal(mod.getCalls().length, 1, 'small streaming code block highlights live');
  assert.match(smallHtml, /syntax-keyword/, 'small streaming block has syntax token classes');

  mod.resetCalls();
  const largeCode = makeTsBlock(6000);
  assert.ok(largeCode.length > mod.STREAMING_HIGHLIGHT_LIMIT);

  const deferredHtml = mod.renderSyntax({ text: largeCode, language: 'typescript', isStreaming: true });
  assert.equal(mod.getCalls().length, 0, 'large open streaming block skips highlightedLines');
  assert.doesNotMatch(deferredHtml, /syntax-keyword/, 'deferred block renders plain monospace text');
  assert.match(deferredHtml, /computeValue/, 'deferred block still displays code text');

  const finalHtml = mod.renderSyntax({ text: largeCode, language: 'typescript', isStreaming: false });
  assert.equal(mod.getCalls().length, 1, 'highlightedLines runs once when isStreaming flips to false');
  assert.match(finalHtml, /syntax-keyword/, 'completed block has full syntax token classes');
});

test('regression: streaming a growing open code fence past 4 KB does not call highlightedLines on every flush', () => {
  mod.resetCalls();
  const fullCode = makeTsBlock(50_000);
  const flushSizes = [];
  for (let size = 4500; size <= fullCode.length; size += 500) flushSizes.push(size);

  for (const size of flushSizes) {
    mod.renderSyntax({ text: fullCode.slice(0, size), language: 'typescript', isStreaming: true, lineNumbers: true });
  }
  assert.equal(
    mod.getCalls().length,
    0,
    `expected 0 highlightedLines calls across ${flushSizes.length} streaming flushes above 4 KB, got ${mod.getCalls().length}`,
  );

  // Final flush when fence closes or streaming stops
  const completedHtml = mod.renderSyntax({ text: fullCode, language: 'typescript', isStreaming: false, lineNumbers: true });
  assert.equal(mod.getCalls().length, 1, 'highlightedLines is invoked exactly once upon completion');
  assert.match(completedHtml, /syntax-keyword/);
});

test('MarkdownSegment marks closed fences as isStreaming=false while streaming=true and unclosed fences as isStreaming=true', () => {
  const closedBody = makeTsBlock(5000);
  const openBody = makeTsBlock(5000);

  // 1. Single unclosed fence while streaming=true -> deferred (0 highlightedLines calls)
  mod.resetCalls();
  const unclosedHtml = mod.renderMarkdown({ text: `Here is the file:\n\n\`\`\`typescript\n${openBody}`, streaming: true });
  assert.equal(mod.getCalls().length, 0, 'unclosed fence above 4 KB defers highlighting while streaming');
  assert.doesNotMatch(unclosedHtml, /syntax-keyword/);

  // 2. Same unclosed fence after streaming stops (cancelled/interrupted) -> highlighted once
  mod.resetCalls();
  const cancelledHtml = mod.renderMarkdown({ text: `Here is the file:\n\n\`\`\`typescript\n${openBody}`, streaming: false });
  assert.equal(mod.getCalls().length, 1, 'cancelled/stopped unclosed fence highlights once');
  assert.match(cancelledHtml, /syntax-keyword/);

  // 3. Closed fence while streaming=true -> highlighted immediately
  mod.resetCalls();
  const closedHtml = mod.renderMarkdown({ text: `\`\`\`typescript\n${closedBody}\`\`\`\n\nContinuing prose...`, streaming: true });
  assert.equal(mod.getCalls().length, 1, 'closed fence highlights immediately even while message is still streaming');
  assert.match(closedHtml, /syntax-keyword/);

  // 4. Multi-fence reply: first closed, second open while streaming=true -> only first highlights
  mod.resetCalls();
  const multiMd = `First block:\n\n\`\`\`typescript\n${closedBody}\`\`\`\n\nSecond block:\n\n\`\`\`typescript\n${openBody}`;
  mod.renderMarkdown({ text: multiMd, streaming: true });
  assert.equal(mod.getCalls().length, 1, 'only the closed fence highlights while the open tail fence defers');
});

test('chunked SyntaxCode renders byte-identical HTML to unchunked reference across chunk boundaries', () => {
  const escapeHtml = (s) =>
    s.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#x27;');

  const referenceHtml = (text, language, lineNumbers, wrap) => {
    const lines = mod.realHighlightedLines(text, language);
    const body = lines
      .map((line, i) => {
        const gutter = lineNumbers ? `<span class="syntax-gutter" aria-hidden="true">${i + 1}</span>` : '';
        const tokens = line
          .map((part) =>
            part.classes.length
              ? `<span class="${part.classes.map((c) => `syntax-${c}`).join(' ')}">${escapeHtml(part.text)}</span>`
              : escapeHtml(part.text),
          )
          .join('');
        const nl = !lineNumbers && i < lines.length - 1 ? '\n' : '';
        return `<span class="syntax-line">${gutter}<span class="syntax-text">${tokens}${nl}</span></span>`;
      })
      .join('');
    return `<pre class="syntax-code ${lineNumbers ? 'code-preview' : ''} ${wrap ? 'is-wrapped' : ''} " data-language="${language}"><code>${body}</code></pre>`;
  };

  const samples = [
    '',
    'const single = 1;',
    '/* multi\n * comment */\n\nconst v = "<tag>&\\"x\\"";\n',
    Array.from({ length: 63 }, (_, i) => `const line${i} = ${i};`).join('\n'),
    Array.from({ length: 64 }, (_, i) => `const line${i} = ${i};`).join('\n'),
    Array.from({ length: 65 }, (_, i) => `const line${i} = ${i};`).join('\n'),
    Array.from({ length: 130 }, (_, i) => (i % 7 === 0 ? '' : `export const item_${i} = "val_${i}";`)).join('\n') + '\n',
  ];

  for (const sample of samples) {
    for (const lineNumbers of [false, true]) {
      for (const wrap of [false, true]) {
        const actual = mod.renderSyntax({ text: sample, language: 'typescript', lineNumbers, wrap, isStreaming: false });
        const expected = referenceHtml(sample, 'typescript', lineNumbers, wrap);
        assert.equal(actual, expected, `byte-identical HTML for len=${sample.length} lineNumbers=${lineNumbers} wrap=${wrap}`);
      }
    }
  }
});

test('Chat.tsx passes streaming={!!m.streaming} to Markdown and CodeFenceBlock memo compares isStreaming', () => {
  const chatSrc = readFileSync(resolve(root, 'src/screens/Chat.tsx'), 'utf8');
  const mdSrc = readFileSync(resolve(root, 'src/components/Markdown.tsx'), 'utf8');

  const streamingMatches = chatSrc.match(/<Markdown\b[^>]*\bstreaming=\{!!m\.streaming\}/g) ?? [];
  assert.equal(streamingMatches.length, 2, 'Chat.tsx passes streaming={!!m.streaming} to both grouped and non-grouped assistant Markdown');
  assert.match(mdSrc, /a\.isStreaming === b\.isStreaming/, 'CodeFenceBlock memo comparator includes isStreaming');
});
