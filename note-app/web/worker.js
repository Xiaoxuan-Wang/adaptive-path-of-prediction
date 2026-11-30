import * as ort from 'onnxruntime-web/webgpu';
import createVerovioModule from 'verovio/wasm';
import { VerovioToolkit } from 'verovio/esm';
import { chooseAction, randomStream, reconstructionInputs } from './policy.js';

const root = new URL('.', import.meta.url);
const url = (name) => new URL(name, root).href;
ort.env.wasm.wasmPaths = url('ort/');
ort.env.wasm.numThreads = 1;

let assetsPromise;
let bridgePromise;
let toolkitPromise;
const sessions = new Map();

function progress(text, fraction) {
  self.postMessage({ type: 'progress', text, fraction });
}

async function fetchAsset(name) {
  const response = await fetch(url(name));
  if (!response.ok) throw new Error('Could not load ' + name);
  return response;
}

async function digest(buffer) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', buffer));
  return [...hash].map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

async function assets() {
  const manifest = await (await fetchAsset('model/model.json')).json();
  const names = ['actor.onnx', 'reconstruction.onnx'];
  const graphs = await Promise.all(names.map(async (name) => {
    const bytes = await (await fetchAsset('model/' + name)).arrayBuffer();
    if (await digest(bytes) !== manifest.files[name]) throw new Error('Model file checksum mismatch for ' + name);
    return new Uint8Array(bytes);
  }));
  return { manifest, graphs };
}

async function loadBridge() {
  const { loadPyodide } = await import(url('pyodide/pyodide.mjs'));
  const pyodide = await loadPyodide({ indexURL: url('pyodide/') });
  const files = await (await fetchAsset('python/files.json')).json();
  pyodide.FS.mkdirTree('/app/note_app');
  pyodide.FS.mkdirTree('/app/defusedxml');
  await Promise.all(files.map(async (file) => {
    const content = await (await fetchAsset('python/' + file)).text();
    pyodide.FS.writeFile('/app/' + file, content);
  }));
  pyodide.runPython('import sys; sys.path.insert(0, "/app"); import web_bridge');
  return pyodide.globals.get('web_bridge');
}

async function sessionPair(backend, graphs) {
  if (!sessions.has(backend)) {
    const opts = { executionProviders: backend === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'] };
    const pair = [];
    try {
      for (const graph of graphs) pair.push(await ort.InferenceSession.create(graph, opts));
      sessions.set(backend, pair);
    } catch (error) {
      await Promise.all(pair.map((session) => session.release()));
      throw error;
    }
  }
  return sessions.get(backend);
}

async function trajectory(pair, rows, limits, seed) {
  const [actor, reconstruction] = pair;
  const count = rows.length;
  const initial = new ort.Tensor('int64', BigInt64Array.from(rows.flat(), BigInt), [1, count, 7]);
  const valid = new ort.Tensor('bool', new Uint8Array(count).fill(1), [1, count]);
  const retained = new Uint8Array(count).fill(1);
  const order = [];
  const random = randomStream(seed);
  for (let step = 0; step < count - 1; step++) {
    const prediction = await actor.run({ rows: initial, valid, retained: new ort.Tensor('bool', retained, [1, count]) });
    const chosen = chooseAction(prediction.probabilities.data, retained, random);
    retained[chosen] = 0;
    order.push(chosen);
  }
  order.push(retained.indexOf(1));
  const costs = [];
  for (let start = 0; start < order.length - 1;) {
    const remaining = order.length - start;
    const batchSize = Math.max(1, Math.min(8, Math.floor(8 * limits.notes ** 2 / remaining ** 2)));
    const stop = Math.min(start + batchSize, order.length - 1);
    const batch = reconstructionInputs(rows, order, start, stop, limits.target_quarters);
    const output = await reconstruction.run({
      rows: new ort.Tensor('int64', batch.context, [batch.count, batch.width, 7]),
      valid: new ort.Tensor('bool', batch.valid, [batch.count, batch.width]),
      target: new ort.Tensor('int64', batch.target, [batch.count, 4]),
    });
    for (const loss of output.ce.data) {
      if (!(Number.isFinite(loss) && loss >= 0)) throw new Error('Invalid reconstruction cross-entropy.');
      costs.push(loss);
    }
    start = stop;
  }
  costs.push(null);
  return { order, costs };
}

async function analyzeWindows(pair, score, config, limits, sourceFile) {
  const rows = [];
  const mapping = [];
  const scores = [];
  for (const [index, window] of score.windows.entries()) {
    const sum = new Float64Array(window.events.length);
    for (const [path, seed] of window.seeds.entries()) {
      progress('Analyzing measure range ' + window.name, (index * config.paths + path) / (score.windows.length * config.paths));
      const input = window.events.map((event) => event.row);
      const { order, costs } = await trajectory(pair, input, limits, seed);
      for (const [position, eventIndex] of order.entries()) {
        const event = window.events[eventIndex];
        const value = (position + 0.5) / order.length;
        rows.push([position + 1, value, costs[position]]);
        sum[eventIndex] += value;
        mapping.push({
          csv_row: rows.length, work_id: score.score_id, score_id: score.score_id, source_file: sourceFile,
          note_id: event.note_id, source_ref: event.sources[0], merged_from: event.sources, window_id: window.name,
          path_id: path + 1, terminal: position === order.length - 1,
        });
      }
    }
    scores.push(Object.fromEntries(
      window.events.flatMap((event, j) => event.sources.map((source) => [source.render_id, sum[j] / config.paths])),
    ));
  }
  return { rows, mapping, scores };
}

async function renderScore(bridge, score, means) {
  toolkitPromise ??= createVerovioModule().then((module) => new VerovioToolkit(module));
  const toolkit = await toolkitPromise;
  toolkit.setOptions({ inputFrom: 'musicxml', scale: 42, adjustPageHeight: true, breaks: 'auto' });
  if (!toolkit.loadData(score.xml)) throw new Error('The score could not be engraved.');
  const pages = [];
  for (const [index, values] of means.entries()) {
    const window = score.windows[index];
    const noteIds = Object.keys(values);
    const missing = new Set(noteIds);
    for (let page = 1; page <= toolkit.getPageCount(); page++) {
      const svg = toolkit.renderToSVG(page);
      const result = JSON.parse(bridge.add_halos(svg, JSON.stringify(values)));
      if (result.missing.length === noteIds.length) continue;
      const pageMissing = new Set(result.missing);
      for (const id of missing) if (!pageMissing.has(id)) missing.delete(id);
      pages.push({ window: window.name, page, svg: result.svg });
    }
    if (missing.size) throw new Error('Could not map ' + missing.size + ' notes to the score.');
  }
  return { pages, renderer: toolkit.getVersion() };
}

self.onmessage = async ({ data }) => {
  try {
    const started = performance.now();
    const { file, name, config } = data;
    progress('Loading models and score reader', 0);
    if (!assetsPromise) assetsPromise = assets().catch((error) => { assetsPromise = null; throw error; });
    if (!bridgePromise) bridgePromise = loadBridge().catch((error) => { bridgePromise = null; throw error; });
    const [{ manifest, graphs }, bridge] = await Promise.all([assetsPromise, bridgePromise]);
    const score = JSON.parse(bridge.read_score(new Uint8Array(file), name, JSON.stringify(config), JSON.stringify(manifest.limits)));
    let result;
    let backend = 'wasm';
    let fallback = null;
    let gpu = null;
    if (config.backend !== 'wasm' && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (adapter) {
          const info = adapter.info || {};
          gpu = { vendor: info.vendor, architecture: info.architecture, device: info.device };
        }
        const software = /(swiftshader|llvmpipe|lavapipe)/i.test(gpu?.architecture || '');
        if (adapter && !software) {
          ort.env.webgpu.adapter = adapter;
          result = await analyzeWindows(await sessionPair('webgpu', graphs), score, config, manifest.limits, name);
          backend = 'webgpu';
        } else {
          fallback = software ? 'Software WebGPU adapter' : 'No WebGPU adapter';
        }
      } catch (error) {
        fallback = String(error);
        progress('Switching to WebAssembly', 0);
      }
    }
    result ??= await analyzeWindows(await sessionPair('wasm', graphs), score, config, manifest.limits, name);
    progress('Engraving the score', 0.97);
    let engraving = { pages: [], renderer: null };
    let renderError = null;
    try {
      engraving = await renderScore(bridge, score, result.scores);
    } catch (error) {
      renderError = String(error.message || error);
    }
    const csv = bridge.format_csv(JSON.stringify(result.rows));
    const noteMap = {
      schema_version: 1, csv_sha256: await digest(new TextEncoder().encode(csv)), rows: result.mapping,
    };
    const run = {
      schema_version: 1, csv_schema_version: 1, software_version: score.software_version,
      model: manifest, config: { ...config, sampler: 'xorshift32-v1' },
      runtime: { onnxruntime: ort.env.versions.web, backend, fallback, gpu, renderer: engraving.renderer },
      sources: [{
        source_file: name, score_id: score.score_id, source_sha256: score.source_sha256,
        musicxml_sha256: score.musicxml_sha256, warnings: score.warnings, converter: null, status: 'completed',
        scopes: score.windows.map((w) => ({ window_id: w.name, first_measure: w.first, last_measure: w.last, notes: w.events.length })),
      }],
    };
    const files = {
      'notes.csv': csv, 'note-map.json': JSON.stringify(noteMap, null, 2) + '\n', 'run.json': JSON.stringify(run, null, 2) + '\n',
    };
    const archiveProxy = bridge.bundle(JSON.stringify(files));
    const archive = archiveProxy.toJs().slice();
    archiveProxy.destroy();
    self.postMessage({
      type: 'result', ...engraving, renderError, files, archive, run, noteCount: result.rows.length,
      elapsed: (performance.now() - started) / 1000,
    }, [archive.buffer]);
  } catch (error) {
    const message = error.message || String(error);
    self.postMessage({ type: 'error', text: message.trim().split('\n').filter(Boolean).at(-1) });
  }
};
