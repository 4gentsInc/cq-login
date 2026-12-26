import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { crc32 } from 'node:zlib';
import { loadEncoder } from '../tools/login.mjs';

const fixtures = new URL('./fixtures/', import.meta.url);
const jazz = await readFile(new URL('jazz.ko.txt', fixtures));
const encode = await loadEncoder();

test('the WASM module imports nothing', async () => {
  const wasm = await readFile(new URL('../dist/cq_login.wasm', import.meta.url));
  const module = await WebAssembly.compile(wasm);
  assert.deepEqual(WebAssembly.Module.imports(module), []);
});

test('the command prints the recorded login code', async () => {
  const script = fileURLToPath(new URL('../tools/login.mjs', import.meta.url));
  const output = execFileSync(process.execPath, [script], { input: jazz });
  assert.deepEqual(output, await readFile(new URL('jazz.login-code.txt', fixtures)));
});

test('the login code keeps its v0.1.0 format', () => {
  const code = encode(jazz);
  assert.match(code, /^cq1\.e5s1\.609\.[\w-]{512}\.[0-9a-f]{8}$/u);
  const [version, model, tokens, encoded, checksum] = code.split('.');
  assert.equal(parseInt(checksum, 16), crc32([version, model, tokens, encoded].join('.')));
  const vector = new Int8Array(Buffer.from(encoded, 'base64url'));
  assert.equal(vector.length, 384);
  assert.equal(Math.max(...Array.from(vector, Math.abs)), 127);
});

test('the encoder handles empty, invalid UTF-8 and long input', () => {
  const samples = [
    [Buffer.alloc(0), 0],
    [Buffer.from(' \n'), 0],
    [Buffer.from([0xff, 0xfe]), 2],
    [Buffer.concat([jazz, jazz, jazz, jazz]), 609 * 4],
  ];
  for (const [input, tokens] of samples) assert.equal(Number(encode(input).split('.')[2]), tokens);
});
