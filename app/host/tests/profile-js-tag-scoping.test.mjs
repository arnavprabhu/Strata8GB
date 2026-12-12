import test from 'node:test';
import assert from 'node:assert/strict';
import { buildProfile } from '../server/agent/profile.mjs';

const MARKER_INPUT = '@@JS:process.env.STRATA_MARKER@@';

test('untrusted @@JS:...@@ strings in profile fields remain quoted literals and never emit !!js tags', () => {
  const profile = buildProfile({
    local: [{
      id: 'local-1',
      label: MARKER_INPUT,
      baseUrl: 'http://127.0.0.1:18080/v1',
      modelId: MARKER_INPUT,
      context: 32768,
    }],
    connections: [{
      id: 'c1',
      name: MARKER_INPUT,
      baseUrl: 'http://127.0.0.1:1/v1',
      protocol: 'openai-chat',
      apiKey: '',
      models: [{ id: MARKER_INPUT, name: MARKER_INPUT }],
    }],
    tools: {
      off: new Set(),
      search: { provider: 'builtin', key: '' },
      servers: {
        demo: {
          command: 'echo',
          args: [MARKER_INPUT],
          env: { API_TOKEN: 'mcp-secret-value' },
        },
        remote: {
          url: 'https://mcp.example.test/sse',
          headers: { Authorization: 'Bearer header-secret-value' },
        },
      },
      blockedFolders: [MARKER_INPUT],
    },
    visualBrowser: {
      api: 'http://127.0.0.1:18791/api/visual-browser',
      token: 'vb-secret-token',
    },
    cognitiveMemory: {
      api: 'http://127.0.0.1:18791/api/memory',
      token: 'mem-secret-token',
    },
  });

  // Untrusted marker must never be rewritten into an unquoted !!js YAML tag.
  assert.doesNotMatch(profile.patch, /(^|[:\[\s,])!!js\s+process\.env\.STRATA_MARKER\b/m);
  // Untrusted marker remains serialized as a quoted JSON string literal.
  assert.ok(profile.patch.includes(JSON.stringify(MARKER_INPUT)));

  // Legitimate internal secret references still emit !!js process.env.<NAME> tags
  // and keep their values exclusively in profile.env.
  assert.match(profile.patch, /"API_TOKEN": !!js process\.env\.STRATA_MCP_0_E_API_TOKEN\b/);
  assert.match(profile.patch, /"Authorization": !!js process\.env\.STRATA_MCP_1_H_AUTHORIZATION\b/);
  assert.match(profile.patch, /"STRATA_VISUAL_BROWSER_API": !!js process\.env\.STRATA_VISUAL_BROWSER_API\b/);
  assert.match(profile.patch, /"STRATA_VISUAL_BROWSER_TOKEN": !!js process\.env\.STRATA_VISUAL_BROWSER_TOKEN\b/);
  assert.match(profile.patch, /"STRATA_MEMORY_API": !!js process\.env\.STRATA_MEMORY_API\b/);
  assert.match(profile.patch, /"STRATA_MEMORY_TOKEN": !!js process\.env\.STRATA_MEMORY_TOKEN\b/);

  assert.equal(profile.env.STRATA_MCP_0_E_API_TOKEN, 'mcp-secret-value');
  assert.equal(profile.env.STRATA_MCP_1_H_AUTHORIZATION, 'Bearer header-secret-value');
  assert.equal(profile.env.STRATA_VISUAL_BROWSER_TOKEN, 'vb-secret-token');
  assert.equal(profile.env.STRATA_MEMORY_TOKEN, 'mem-secret-token');

  assert.ok(!profile.patch.includes('mcp-secret-value'));
  assert.ok(!profile.patch.includes('header-secret-value'));
  assert.ok(!profile.patch.includes('vb-secret-token'));
  assert.ok(!profile.patch.includes('mem-secret-token'));
});

test('reproduction check: connection, model, and MCP args with @@JS:process.env.STRATA_MARKER@@ do not emit !!js', () => {
  const profile = buildProfile({
    local: [],
    connections: [{
      id: 'c1',
      name: MARKER_INPUT,
      baseUrl: 'http://127.0.0.1:1/v1',
      protocol: 'openai-chat',
      apiKey: '',
      models: [{ id: MARKER_INPUT, name: MARKER_INPUT }],
    }],
    tools: {
      off: new Set(),
      search: { provider: 'builtin', key: '' },
      servers: { demo: { command: 'echo', args: [MARKER_INPUT] } },
      blockedFolders: [],
    },
  });
  assert.doesNotMatch(profile.patch, /(^|[:\[\s,])!!js\s+process\.env\.STRATA_MARKER\b/m);
});

test('signature and toolsSignature stay deterministic across repeated buildProfile calls with secret env refs', () => {
  const input = {
    local: [],
    connections: [],
    tools: {
      off: new Set(),
      search: { provider: 'builtin', key: '' },
      servers: {
        demo: { command: 'node', args: ['srv.js'], env: { TOKEN: 'secret-1' } },
        remote: { url: 'https://mcp.example.test', headers: { 'X-Api-Key': 'secret-2' } },
      },
      blockedFolders: [],
    },
    visualBrowser: { api: 'http://127.0.0.1:18791/vb', token: 'vb-tok' },
    cognitiveMemory: { api: 'http://127.0.0.1:18791/mem', token: 'mem-tok' },
  };

  const first = buildProfile(input);
  const second = buildProfile(input);

  assert.equal(first.patch, second.patch);
  assert.equal(first.signature, second.signature);
  assert.equal(first.toolsSignature, second.toolsSignature);
});
