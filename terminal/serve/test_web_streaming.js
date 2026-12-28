// Incremental segment DOM rendering and linear math substitution (serve/web/app.js + math.js), run in Node.
//   node terminal/serve/test_web_streaming.js
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = path.join(__dirname, "web");
const math = require(path.join(web, "math.js"));
const appSrc = fs.readFileSync(path.join(web, "app.js"), "utf8");

class FakeTextNode {
  constructor(data) {
    this.nodeType = 3;
    this.data = String(data);
    this.appendCalls = [];
  }
  appendData(s) {
    this.appendCalls.push(s);
    this.data += s;
  }
}

class FakeElement {
  constructor(tag = "div") {
    this.tagName = tag.toUpperCase();
    this.className = "";
    this.children = [];
    this.parentNode = null;
    this.dataset = {};
    this.hidden = false;
    this._innerHTML = "";
    this.innerHTMLWrites = 0;
    this.textContentWrites = 0;
    this._textNode = null;
    this.classList = {
      _set: new Set(),
      add(c) { this._set.add(c); },
      remove(c) { this._set.delete(c); },
      contains(c) { return this._set.has(c); },
    };
  }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) {
    this._innerHTML = String(v);
    this.innerHTMLWrites++;
    this.children = [];
    this._textNode = null;
    if (this._innerHTML.startsWith('<div class="msg-error">')) {
      this.appendChild(new FakeElement("div"));
    }
  }
  get textContent() { return this._textNode ? this._textNode.data : ""; }
  set textContent(v) {
    this.textContentWrites++;
    this._textNode = new FakeTextNode(v);
    this.children = [];
  }
  get firstChild() { return this.children[0] || this._textNode || null; }
  get lastChild() { return this.children[this.children.length - 1] || this._textNode || null; }
  get nextSibling() {
    if (!this.parentNode) return null;
    const i = this.parentNode.children.indexOf(this);
    return i >= 0 && i + 1 < this.parentNode.children.length ? this.parentNode.children[i + 1] : null;
  }
  appendChild(c) {
    c.parentNode = this;
    this.children.push(c);
    return c;
  }
  insertBefore(c, ref) {
    c.parentNode = this;
    if (!ref) { this.children.push(c); return c; }
    const i = this.children.indexOf(ref);
    if (i < 0) this.children.push(c);
    else this.children.splice(i, 0, c);
    return c;
  }
  remove() {
    if (!this.parentNode) return;
    const i = this.parentNode.children.indexOf(this);
    if (i >= 0) this.parentNode.children.splice(i, 1);
    this.parentNode = null;
  }
  querySelectorAll() { return []; }
}

function makeMessageElement() {
  const det = new FakeElement("details");
  det.open = false;
  det.hidden = true;
  const thinkTitle = new FakeElement("span");
  const thinking = new FakeElement("div");
  const bubble = new FakeElement("div");
  const metaText = new FakeElement("span");
  const copyBtn = new FakeElement("button");
  const finishBtn = new FakeElement("button");
  const map = {
    "details.think": det,
    ".think-title": thinkTitle,
    ".thinking": thinking,
    ".st-bubble": bubble,
    ".meta-text": metaText,
    "[data-msg-copy]": copyBtn,
    "[data-msg-finish]": finishBtn,
  };
  return {
    det, thinkTitle, thinking, bubble, metaText, copyBtn, finishBtn,
    querySelector(sel) { return map[sel] || null; },
  };
}

function loadAppHarness() {
  const s1 = appSrc.indexOf("function inline(s)");
  const e1 = appSrc.indexOf("// ------------------------------------------------------------------ Chat");
  const s2 = appSrc.indexOf("const TOOL_STATE =");
  const e2 = appSrc.indexOf("function renderChat()");
  assert.ok(s1 >= 0 && e1 > s1 && s2 >= 0 && e2 > s2, "expected app.js sections");

  const mathHydrateCalls = [];
  const imageHydrateCalls = [];
  const ctx = {
    esc: (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c])),
    tr: (_k, d) => d,
    fmt: (n) => String(n),
    icon: (name) => `<svg data-icon="${name}"></svg>`,
    StrataPreview: {
      canPreview: (lang, code) => (lang === "svg" || lang === "html") && code.trim().length > 0,
      kindOf: (lang) => (lang === "svg" ? "svg" : "page"),
    },
    StrataMath: {
      ...math,
      hydrate(container) { mathHydrateCalls.push(container); },
    },
    settings: { math: false, show: true },
    window: { addEventListener() {} },
    document: { createElement: (t) => new FakeElement(t) },
    canFinishFromThinking: () => false,
    headers: () => ({}),
    URL: { revokeObjectURL() {}, createObjectURL: () => "blob:test" },
  };
  vm.createContext(ctx);
  vm.runInContext(appSrc.slice(s1, e1) + "\n" + appSrc.slice(s2, e2), ctx);
  // Wrap hydrateToolImages so we can observe exact container calls.
  ctx.hydrateToolImages = (root) => { imageHydrateCalls.push(root); };
  return { ctx, mathHydrateCalls, imageHydrateCalls };
}

const cases = {
  split_segments_boundaries() {
    const { ctx } = loadAppHarness();
    const splitMarkdownSegments = (t) => Array.from(ctx.splitMarkdownSegments(t));

    // Plain paragraphs split at blank lines and preserve exact text.
    const plain = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.";
    const plainSegs = splitMarkdownSegments(plain);
    assert.deepEqual(plainSegs, ["First paragraph.\n\n", "Second paragraph.\n\n", "Third paragraph."]);
    assert.equal(plainSegs.join(""), plain);

    // Leading blank lines do not produce an empty first segment.
    const leading = "\n\nHello world\n\nNext";
    assert.deepEqual(splitMarkdownSegments(leading), ["\n\nHello world\n\n", "Next"]);

    // Blank lines inside backtick and tilde fences do not split.
    const fenced = "Before\n\n```js\nconst a = 1;\n\nconst b = 2;\n```\n\n~~~py\nx = 1\n\ny = 2\n~~~\n\nAfter";
    const fencedSegs = splitMarkdownSegments(fenced);
    assert.deepEqual(fencedSegs, [
      "Before\n\n",
      "```js\nconst a = 1;\n\nconst b = 2;\n```\n\n",
      "~~~py\nx = 1\n\ny = 2\n~~~\n\n",
      "After",
    ]);
    assert.equal(fencedSegs.join(""), fenced);

    // Blank lines inside $$ and \[ display math blocks do not split.
    const mathDoc = "Intro\n\n$$\na = 1\n\nb = 2\n$$\n\n\\[\nc = 3\n\nd = 4\n\\]\n\nOutro";
    const mathSegs = splitMarkdownSegments(mathDoc);
    assert.deepEqual(mathSegs, [
      "Intro\n\n",
      "$$\na = 1\n\nb = 2\n$$\n\n",
      "\\[\nc = 3\n\nd = 4\n\\]\n\n",
      "Outro",
    ]);
    assert.equal(mathSegs.join(""), mathDoc);

    // Inline code `$$`, escaped \$$, and URLs with $$ do not hold splits.
    const nonMath = "Use `$$` and \\$$ and [link](https://example.com/$$/x)\n\nNext paragraph";
    assert.deepEqual(splitMarkdownSegments(nonMath), [
      "Use `$$` and \\$$ and [link](https://example.com/$$/x)\n\n",
      "Next paragraph",
    ]);

    // Unclosed fence or display math stays in the active trailing segment.
    const unclosedFence = "Done\n\n```js\nlet x = 1;\n\nlet y = 2;";
    assert.deepEqual(splitMarkdownSegments(unclosedFence), ["Done\n\n", "```js\nlet x = 1;\n\nlet y = 2;"]);
    const unclosedMath = "Done\n\n$$x^2 +\n\ny^2";
    assert.deepEqual(splitMarkdownSegments(unclosedMath), ["Done\n\n", "$$x^2 +\n\ny^2"]);
  },

  segmented_matches_full_buffer() {
    const sample = [
      "# Main Title\n\n",
      "Intro with **bold**, *italic*, `code`, [site](https://example.com/$x$), price $5 and $10, and inline math $x^2 + y^2$ plus \\(z+1\\).\n\n",
      "## Subsection\n\n",
      "> A quoted line with $a/b$.\n\n",
      "---\n\n",
      "- Bullet one\n  continued line\n- Bullet two with $\\alpha$\n\n",
      "1. Step one\n2. Step two\n\n",
      "| Col A | Col B |\n| --- | --- |\n| $x$ | **val** |\n| 1 | 2 |\n\n",
      "$$\n\\int_0^1 f(x)\\,dx\n\n= F(1) - F(0)\n$$\n\n",
      "\\[\n\\sum_{i=1}^n i = \\frac{n(n+1)}{2}\n\\]\n\n",
      "```svg\n<svg viewBox=\"0 0 10 10\">\n\n<circle cx=\"5\" cy=\"5\" r=\"4\"/></svg>\n```\n\n",
      "Trailing paragraph after code and math.",
    ].join("");

    const toolImgHash = "a".repeat(64);
    for (const mathOn of [false, true]) {
      const { ctx } = loadAppHarness();
      ctx.settings.math = mathOn;
      const el = makeMessageElement();
      const m = { role: "assistant", text: "", reasoning: "", tools: [] };

      const tool1At = sample.indexOf("## Subsection");
      const tool2At = sample.indexOf("```svg");
      let added1 = false, added2 = false;

      for (let i = 0; i < sample.length; i += 17) {
        m.text += sample.slice(i, i + 17);
        if (!added1 && m.text.length >= tool1At) {
          m.tools.push({ id: "t1", name: "search", server: "mcp", tool: "search", at: tool1At, state: "running", arguments: { q: "strata" } });
          added1 = true;
        }
        if (added1 && m.tools[0].state === "running" && m.text.length >= tool1At + 40) {
          Object.assign(m.tools[0], {
            state: "done", ok: true, result: "found 3 items", chars: 13, ms: 420,
            images: [{ url: `tool-media/${toolImgHash}.png`, name: "plot.png" }],
          });
        }
        if (!added2 && m.text.length >= tool2At) {
          m.tools.push({ id: "t2", name: "calc", at: tool2At, state: "done", ok: true, result: "42", open: true });
          added2 = true;
        }
        ctx.updateAssistant(el, m, true);
      }

      const streamedHtml = el.bubble.children.map((c) => c.innerHTML).join("");
      const fullHtml = ctx.answerHtml(m);
      assert.equal(streamedHtml, fullHtml, `streamed HTML must match full buffer (math=${mathOn})`);
      assert.ok(el.bubble.classList.contains("cursor"), "cursor present while streaming");

      // Finalize (streaming=false)
      ctx.updateAssistant(el, m, false);
      assert.equal(el.bubble.innerHTML, fullHtml, `finalized HTML must match full buffer (math=${mathOn})`);
      assert.equal(el.bubble._inc, null, "incremental state cleared on finalize");
      assert.ok(!el.bubble.classList.contains("cursor"), "cursor removed on finalize");
    }
  },

  completed_segments_stable_and_not_rehydrated() {
    const { ctx, mathHydrateCalls } = loadAppHarness();
    ctx.settings.math = true;
    const el = makeMessageElement();
    const m = { role: "assistant", text: "" };

    // Frame 1: first paragraph with blank line
    m.text = "First paragraph with $a^2$.\n\n";
    ctx.updateAssistant(el, m, true);
    assert.equal(el.bubble.children.length, 1);
    const firstNode = el.bubble.children[0];
    const firstWritesAfterInit = firstNode.innerHTMLWrites;

    // Frame 2: second paragraph starts -> firstNode is promoted in place without re-writing or re-hydrating
    mathHydrateCalls.length = 0;
    m.text += "Second ";
    ctx.updateAssistant(el, m, true);
    assert.equal(el.bubble.children.length, 2);
    assert.strictEqual(el.bubble.children[0], firstNode, "completed segment DOM node must be preserved");
    assert.equal(firstNode.innerHTMLWrites, firstWritesAfterInit, "promoted segment must not rewrite innerHTML");
    assert.ok(!mathHydrateCalls.includes(firstNode), "completed segment must not be re-hydrated");
    assert.deepEqual(mathHydrateCalls, [el.bubble.children[1]], "only trailing segment is hydrated");

    // Frames 3..5: more chunks arrive in second and third paragraphs
    const secondNode = el.bubble.children[1];
    m.text += "paragraph with $b^2$.\n\n";
    ctx.updateAssistant(el, m, true);
    const secondWritesAfterDone = secondNode.innerHTMLWrites;

    mathHydrateCalls.length = 0;
    m.text += "Third paragraph ";
    ctx.updateAssistant(el, m, true);
    m.text += "keeps streaming $c^2$.";
    ctx.updateAssistant(el, m, true);

    assert.equal(el.bubble.children.length, 3);
    assert.strictEqual(el.bubble.children[0], firstNode);
    assert.strictEqual(el.bubble.children[1], secondNode);
    assert.equal(firstNode.innerHTMLWrites, firstWritesAfterInit);
    assert.equal(secondNode.innerHTMLWrites, secondWritesAfterDone);
    assert.ok(!mathHydrateCalls.includes(firstNode), "first segment never re-hydrated");
    assert.ok(!mathHydrateCalls.includes(secondNode), "second segment never re-hydrated");
  },

  tool_blocks_and_images_stable() {
    const { ctx, imageHydrateCalls } = loadAppHarness();
    const el = makeMessageElement();
    const hash = "b".repeat(64);
    const m = { role: "assistant", text: "Before tool.\n\n", tools: [] };
    ctx.updateAssistant(el, m, true);
    const beforeSeg = el.bubble.children[0];

    // Add tool in running state
    const tool = { id: "t1", name: "draw", at: m.text.length, state: "running", arguments: { prompt: "cat" } };
    m.tools.push(tool);
    ctx.updateAssistant(el, m, true);
    assert.equal(el.bubble.children.length, 2);
    const toolWrap = el.bubble.children[1];
    const toolWrites1 = toolWrap.innerHTMLWrites;
    assert.equal(imageHydrateCalls.length, 0);

    // Tool finishes with an image
    Object.assign(tool, { state: "done", ok: true, result: "ok", ms: 300, images: [{ url: `tool-media/${hash}.png`, name: "cat.png" }] });
    ctx.updateAssistant(el, m, true);
    assert.equal(el.bubble.children.length, 3);
    assert.strictEqual(el.bubble.children[0], beforeSeg);
    assert.strictEqual(el.bubble.children[1], toolWrap);
    const imgWrap = el.bubble.children[2];
    assert.equal(toolWrap.innerHTMLWrites, toolWrites1 + 1, "tool block updates on state/result change");
    assert.deepEqual(imageHydrateCalls, [imgWrap], "hydrateToolImages runs only on new image container");

    // Stream text after the tool: tool block and image block stay untouched
    const toolWrites2 = toolWrap.innerHTMLWrites;
    const imgWrites = imgWrap.innerHTMLWrites;
    imageHydrateCalls.length = 0;
    m.text += "After tool ";
    ctx.updateAssistant(el, m, true);
    m.text += "continues streaming.";
    ctx.updateAssistant(el, m, true);
    assert.strictEqual(el.bubble.children[1], toolWrap);
    assert.strictEqual(el.bubble.children[2], imgWrap);
    assert.equal(toolWrap.innerHTMLWrites, toolWrites2, "tool block not rewritten while text streams");
    assert.equal(imgWrap.innerHTMLWrites, imgWrites, "tool image block not rewritten while text streams");
    assert.equal(imageHydrateCalls.length, 0, "tool images not re-hydrated while text streams");

    // Toggle tool.open: only toolWrap updates, not imgWrap or text segments
    tool.open = true;
    ctx.updateAssistant(el, m, true);
    assert.equal(toolWrap.innerHTMLWrites, toolWrites2 + 1, "tool block updates when open flag changes");
    assert.equal(imgWrap.innerHTMLWrites, imgWrites, "tool image block untouched on open toggle");
    assert.equal(imageHydrateCalls.length, 0, "tool images not re-hydrated on open toggle");
    assert.equal(el.bubble.children.map((c) => c.innerHTML).join(""), ctx.answerHtml(m));
  },

  reasoning_delta_and_skip_unchanged() {
    const { ctx } = loadAppHarness();
    const el = makeMessageElement();
    const m = { role: "assistant", text: "", reasoning: "Step 1." };

    ctx.updateAssistant(el, m, true);
    assert.equal(el.thinking.textContent, "Step 1.");
    assert.equal(el.thinking.textContentWrites, 1);

    // Streaming more reasoning appends delta to existing Text node
    m.reasoning += " Step 2.";
    ctx.updateAssistant(el, m, true);
    assert.equal(el.thinking.textContent, "Step 1. Step 2.");
    assert.equal(el.thinking.textContentWrites, 1, "no full textContent rewrite on append");
    assert.deepEqual(el.thinking.lastChild.appendCalls, [" Step 2."]);

    // Answer starts streaming while user keeps details.think open; reasoning unchanged -> no DOM writes
    el.det.open = true;
    el.det.dataset.touched = "1";
    m.text = "Answer token 1";
    ctx.updateAssistant(el, m, true);
    m.text += " token 2";
    ctx.updateAssistant(el, m, true);
    assert.equal(el.thinking.textContentWrites, 1, "unchanged reasoning not rewritten");
    assert.deepEqual(el.thinking.lastChild.appendCalls, [" Step 2."], "no spurious appendData");
  },

  finalization_error_and_math_toggle() {
    const { ctx } = loadAppHarness();
    ctx.settings.math = false;
    const el = makeMessageElement();
    const m = { role: "assistant", text: "Formula: $x^2$\n\nMore text" };

    ctx.updateAssistant(el, m, true);
    assert.ok(!el.bubble.children.map((c) => c.innerHTML).join("").includes("chat-math"));

    // Toggle settings.math ON mid-stream -> clean rebuild with math spans
    ctx.settings.math = true;
    ctx.updateAssistant(el, m, true);
    const withMath = el.bubble.children.map((c) => c.innerHTML).join("");
    assert.ok(withMath.includes('class="chat-math"'), "math toggle mid-stream re-renders formulas");
    assert.equal(withMath, ctx.answerHtml(m));

    // Set m.error mid-stream -> clears incremental state and cursor
    m.error = "Connection lost";
    ctx.updateAssistant(el, m, true);
    assert.equal(el.bubble._inc, null);
    assert.ok(!el.bubble.classList.contains("cursor"));
    assert.ok(el.bubble.innerHTML.includes("msg-error"));
  },

  math_linear_substitution_special_chars() {
    // Dollar replacement patterns ($&, $$, $1) in formula source must stay literal.
    const fmt = (t) => `<p>${t}</p>`;
    const html = math.markdown("Value $a \\& b$ and $$x$$ and $1$", fmt);
    assert.ok(html.includes('data-math="a%20%5C%26%20b"'), html);
    assert.ok(html.includes('data-math="x"'), html);
    // Many formulas in one buffer
    const many = Array.from({ length: 200 }, (_, i) => `$x_${i}$`).join(" ");
    const out = math.markdown(many, fmt);
    assert.equal((out.match(/class="chat-math"/g) || []).length, 200);
    assert.ok(!out.includes("STRATAMATHPLACEHOLDER"), "all placeholders substituted");
  },
};

(async () => {
  const name = process.argv[2];
  const run = name ? [[name, cases[name]]] : Object.entries(cases);
  if (name && !cases[name]) throw new Error("unknown test " + name);
  for (const [n, fn] of run) { await fn(); console.log("ok " + n); }
})().catch((e) => { console.error(e); process.exitCode = 1; });
