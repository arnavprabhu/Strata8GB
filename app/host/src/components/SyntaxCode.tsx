import { memo, useEffect, useMemo, useState } from 'react';
import { codeLanguage } from '../lib/code-language';
import type { CodeToken } from '../lib/syntax';
/** The Prism grammars are a separate file (src/lib/syntax.ts), fetched by the first code block when needed. Until it is here a block shows its text uncoloured. */
type Highlighter = typeof import('../lib/syntax');
let loaded: Highlighter | null = null;
let loading: Promise<Highlighter | null> | null = null;
export function loadHighlighter(): Promise<Highlighter | null> {
 loading ??= import('../lib/syntax').then(module => (loaded = module), () => { loading = null; return null; });
 return loading;
}
/** Open streaming code fences above this size render plain monospace text until closed or streaming stops. */
export const STREAMING_HIGHLIGHT_LIMIT = 4096;
/** Fixed line chunk size so React only reconciles the growing tail chunk during streaming flushes. */
export const SYNTAX_CHUNK_LINES = 64;
function splitPlainChunks(text: string): string[] {
 const rawLines = text.split('\n');
 const chunks: string[] = [];
 for (let start = 0; start < rawLines.length; start += SYNTAX_CHUNK_LINES)
  chunks.push(rawLines.slice(start, start + SYNTAX_CHUNK_LINES).join('\n'));
 return chunks;
}
function splitTokenChunks(lines: CodeToken[][]): CodeToken[][][] {
 const chunks: CodeToken[][][] = [];
 for (let start = 0; start < lines.length; start += SYNTAX_CHUNK_LINES)
  chunks.push(lines.slice(start, start + SYNTAX_CHUNK_LINES));
 return chunks;
}
const PlainLineChunk = memo(function PlainLineChunk({ text, startLine, lineNumbers, isLastChunk }: { text: string; startLine: number; lineNumbers: boolean; isLastChunk: boolean }) {
 const lines = text.split('\n');
 return <>{lines.map((line, offset) => {
  const i = startLine + offset;
  const needNewline = !lineNumbers && (!isLastChunk || offset < lines.length - 1);
  return <span className="syntax-line" key={i}>{lineNumbers ? <span className="syntax-gutter" aria-hidden="true">{i + 1}</span> : null}<span className="syntax-text">{line}{needNewline ? '\n' : ''}</span></span>;
 })}</>;
});
const HighlightedLineChunk = memo(function HighlightedLineChunk({ lines, startLine, lineNumbers, isLastChunk }: { lines: CodeToken[][]; startLine: number; lineNumbers: boolean; isLastChunk: boolean }) {
 return <>{lines.map((line, offset) => {
  const i = startLine + offset;
  const needNewline = !lineNumbers && (!isLastChunk || offset < lines.length - 1);
  return <span className="syntax-line" key={i}>{lineNumbers ? <span className="syntax-gutter" aria-hidden="true">{i + 1}</span> : null}<span className="syntax-text">{line.map((part, j) => part.classes.length ? <span className={part.classes.map(c => `syntax-${c}`).join(' ')} key={j}>{part.text}</span> : part.text)}{needNewline ? '\n' : ''}</span></span>;
 })}</>;
});
export const SyntaxCode = memo(function SyntaxCode({ text, language = '', filename, lineNumbers = false, wrap = false, isStreaming = false, className = '' }: { text: string; language?: string; filename?: string; lineNumbers?: boolean; wrap?: boolean; isStreaming?: boolean; className?: string }) {
 const resolved = filename ? codeLanguage(filename, true) : codeLanguage(language);
 const [highlighter, setHighlighter] = useState<Highlighter | null>(loaded);
 useEffect(() => { if (highlighter) return; let live = true; void loadHighlighter().then(module => { if (live && module) setHighlighter(module); }); return () => { live = false; }; }, [highlighter]);
 const deferHighlight = isStreaming && text.length > STREAMING_HIGHLIGHT_LIMIT;
 const plainChunks = useMemo(() => (deferHighlight || !highlighter ? splitPlainChunks(text) : null), [deferHighlight, highlighter, text]);
 const highlightedChunks = useMemo(() => (!deferHighlight && highlighter ? splitTokenChunks(highlighter.highlightedLines(text, resolved)) : null), [deferHighlight, highlighter, text, resolved]);
 return <pre className={`syntax-code ${lineNumbers ? 'code-preview' : ''} ${wrap ? 'is-wrapped' : ''} ${className}`} data-language={resolved}><code>{highlightedChunks
  ? highlightedChunks.map((chunk, idx) => <HighlightedLineChunk key={idx} lines={chunk} startLine={idx * SYNTAX_CHUNK_LINES} lineNumbers={lineNumbers} isLastChunk={idx === highlightedChunks.length - 1} />)
  : plainChunks!.map((chunk, idx) => <PlainLineChunk key={idx} text={chunk} startLine={idx * SYNTAX_CHUNK_LINES} lineNumbers={lineNumbers} isLastChunk={idx === plainChunks!.length - 1} />)}</code></pre>;
});
