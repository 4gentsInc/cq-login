// Runs the same import-free WebAssembly as the browser, using Node.js only.
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { stdin } from 'node:process';
import { buffer } from 'node:stream/consumers';
import { fileURLToPath } from 'node:url';

export async function loadEncoder(directory = fileURLToPath(new URL('../dist/', import.meta.url))) {
  const [wasm, model] = await Promise.all(
    ['cq_login.wasm', 'model.cqm'].map((name) => readFile(join(directory, name))),
  );
  const { instance } = await WebAssembly.instantiate(wasm, {});
  const core = instance.exports;

  function pass(name, bytes) {
    const at = core.alloc(bytes.length) >>> 0;
    new Uint8Array(core.memory.buffer, at, bytes.length).set(bytes);
    return core[name](at, bytes.length) >>> 0;
  }

  if (!pass('load', model)) throw new Error('The model file is damaged.');

  return (bytes) => {
    const at = pass('run', bytes);
    const size = new DataView(core.memory.buffer).getUint32(at, true);
    try {
      return Buffer.from(core.memory.buffer, at + 4, size).toString('utf8');
    } finally {
      core.release(at, size + 4);
    }
  };
}

if (import.meta.main) {
  const encode = await loadEncoder(process.argv[2]);
  console.log(encode(await buffer(stdin)));
}
