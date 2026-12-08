// Prepares static web assets that Metro cannot produce itself:
//  1. bundles the inference Web Worker (worker/detector.worker.ts) with esbuild
//  2. copies ONNX Runtime Web's .wasm/.mjs runtime files
//  3. copies exported models (+ metadata) from ml/artifacts/models
// Output goes to public/ (served as-is by Expo web) and is git-ignored.
import { build } from 'esbuild';
import { cpSync, existsSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const appDir = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const repoRoot = resolve(appDir, '..', '..');
const publicDir = join(appDir, 'public');
const require = createRequire(join(appDir, 'package.json'));

// 1. Worker bundle
await build({
  entryPoints: [join(appDir, 'worker', 'detector.worker.ts')],
  outfile: join(publicDir, 'workers', 'detector.js'),
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: 'es2022',
  minify: true,
  sourcemap: true,
  logLevel: 'warning',
  // ORT loads its wasm glue at runtime from ort.env.wasm.wasmPaths; do not inline it.
  external: ['*.wasm'],
});
console.log('✓ worker → public/workers/detector.js');

// 2. ONNX Runtime Web runtime files
// onnxruntime-web does not export its package.json, so walk up from its entry file.
let ortRoot = dirname(require.resolve('onnxruntime-web'));
while (!existsSync(join(ortRoot, 'package.json'))) ortRoot = dirname(ortRoot);
const ortDist = join(ortRoot, 'dist');
const ortOut = join(publicDir, 'ort');
mkdirSync(ortOut, { recursive: true });
const ortFiles = readdirSync(ortDist).filter((f) => /^ort-wasm.*\.(wasm|mjs)$/.test(f));
for (const f of ortFiles) cpSync(join(ortDist, f), join(ortOut, f));
console.log(`✓ onnxruntime-web runtime (${ortFiles.length} files) → public/ort/`);

// 3. Models
const modelsSrc = join(repoRoot, 'ml', 'artifacts', 'models');
const modelsOut = join(publicDir, 'models');
mkdirSync(modelsOut, { recursive: true });
if (!existsSync(modelsSrc)) {
  console.warn('! No models found in ml/artifacts/models. Run ml/export/export_baseline.py first (see README).');
} else {
  const files = readdirSync(modelsSrc).filter((f) => f.endsWith('.onnx') || f.endsWith('.json'));
  for (const f of files) cpSync(join(modelsSrc, f), join(modelsOut, f));
  const index = files.filter((f) => f.endsWith('.json')).map((f) => f.replace(/\.json$/, ''));
  writeFileSync(join(modelsOut, 'index.json'), JSON.stringify({ models: index }, null, 2));
  console.log(`✓ models (${index.join(', ') || 'none'}) → public/models/`);
}
