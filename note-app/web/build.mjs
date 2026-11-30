import { execFileSync } from 'node:child_process';
import { copyFile, cp, mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = path.dirname(fileURLToPath(import.meta.url));
const [modelArg] = process.argv.slice(2);
if (!modelArg) throw new Error('Use npm run build -- /path/to/verified/model.');
const model = path.resolve(modelArg);
const manifest = JSON.parse(await readFile(path.join(model, 'model.json'), 'utf8'));
const dist = path.join(here, 'dist');
const graph = ['actor.onnx', 'reconstruction.onnx'];
for (const dir of ['model', 'ort', 'pyodide', 'python/note_app', 'third-party']) {
  await mkdir(path.join(dist, dir), { recursive: true });
}
for (const file of [...graph, 'model.json']) {
  await copyFile(path.join(model, file), path.join(dist, 'model', file));
}
for (const file of ['index.html', 'style.css']) await copyFile(file, path.join(dist, file));
await copyFile(path.join(here, '../../datasets/examples/two-voices.musicxml'), path.join(dist, 'example.musicxml'));
const ortDist = path.join(here, 'node_modules/onnxruntime-web/dist');
for (const file of await readdir(ortDist)) {
  if (file.startsWith('ort-wasm-simd-threaded') && !file.includes('jspi')) {
    await copyFile(path.join(ortDist, file), path.join(dist, 'ort', file));
  }
}
const pyDist = path.join(here, 'node_modules/pyodide');
for (const file of ['pyodide.mjs', 'pyodide.asm.js', 'pyodide.asm.wasm', 'pyodide-lock.json', 'python_stdlib.zip']) {
  await copyFile(path.join(pyDist, file), path.join(dist, 'pyodide', file));
}
const shared = path.join(here, '../src/note_app');
const pyFiles = ['__init__.py', 'score.py', 'encoding.py', 'render.py', 'sampling.py', 'csv_output.py'];
for (const file of pyFiles) await copyFile(path.join(shared, file), path.join(dist, 'python/note_app', file));
await copyFile('web_bridge.py', path.join(dist, 'python', 'web_bridge.py'));
const defusedPath = execFileSync(process.env.PYTHON || 'python3', [
  '-c', 'import defusedxml, pathlib; print(pathlib.Path(defusedxml.__file__).parent)',
], { encoding: 'utf8' }).trim();
const defusedFiles = (await readdir(defusedPath)).filter((file) => file.endsWith('.py'));
await mkdir(path.join(dist, 'python/defusedxml'), { recursive: true });
for (const file of defusedFiles) await copyFile(path.join(defusedPath, file), path.join(dist, 'python/defusedxml', file));
const pythonFiles = [
  ...pyFiles.map((file) => 'note_app/' + file),
  ...defusedFiles.map((file) => 'defusedxml/' + file),
  'web_bridge.py',
];
await writeFile(path.join(dist, 'python/files.json'), JSON.stringify(pythonFiles));
for (const dependency of ['onnxruntime-web', 'pyodide', 'verovio']) {
  const root = path.join(here, 'node_modules', dependency);
  const licenses = (await readdir(root)).filter((file) => /^(license|notice)/i.test(file));
  for (const file of licenses) await cp(path.join(root, file), path.join(dist, 'third-party', dependency + '-' + file));
}
const defusedLicense = execFileSync(process.env.PYTHON || 'python3', [
  '-c', 'from importlib.metadata import distribution; d=distribution("defusedxml"); print(next(str(d.locate_file(f)) for f in d.files if "/LICENSE" in str(f)))',
], { encoding: 'utf8' }).trim();
await copyFile(defusedLicense, path.join(dist, 'third-party', 'defusedxml-LICENSE'));
await build({
  entryPoints: { 'app': 'app.js', 'worker': 'worker.js' },
  bundle: true,
  outdir: dist,
  format: 'esm',
  target: 'es2022',
  platform: 'browser',
  minify: true,
  external: ['fs', 'path', 'url', 'module', 'node:*'],
});
console.log('Built Note APP with ' + manifest.model_id);
