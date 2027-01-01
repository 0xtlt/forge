// Node's --check can parse a .ts or .mts file as plain JavaScript when
// it has no imports. Ask the public ESM loader to parse a TypeScript
// module. A mandatory import fails before linking or evaluation. Append
// it to preserve the original line numbers in syntax errors.
// No application dependency is loaded, even for an entry with no imports.
import * as Module from 'node:module';
import { readFileSync } from 'node:fs';
const hook = String.raw`
let source;
export function initialize(text) { source = text; }
export function resolve(id) {
  if (id === 'forge:check') return {url: id, shortCircuit: true};
  throw Object.assign(new Error('parsed'), {code: 'FORGE_PARSED'});
}
export function load() {
  return {format: 'module-typescript', shortCircuit: true, source: Buffer.from(source + '\nimport "forge:stop";')};
}
`;
const url = 'data:text/javascript,' + encodeURIComponent(hook);
const data = readFileSync(process.argv[1], 'utf8').replace(/^(?:\uFEFF)?#![^\r\n]*/, '');
if (Module.registerHooks) {
  const hooks = await import(url);
  hooks.initialize(data);
  Module.registerHooks(hooks);
} else {
  Module.register(url, { data });
}
try { await import('forge:check'); }
catch (error) { if (error.code !== 'FORGE_PARSED') throw error; }
