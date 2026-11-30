const byId = (id) => document.getElementById(id);
const form = byId('settings');
const input = byId('score-file');
const drop = byId('drop');
const analyze = byId('analyze');
const cancel = byId('cancel');
const status = byId('status');
const progress = byId('progress');
const page = byId('page');
const scoreImage = byId('score');
const inputs = form.querySelectorAll('.options input, .options select');
let selected;
let worker;
let result;
let previewUrl;
let request = 0;

function setStatus(message, isError = false) {
  status.textContent = message;
  status.classList.toggle('error', isError);
}

function setBusy(busy) {
  analyze.disabled = busy || !selected;
  cancel.hidden = !busy;
  progress.hidden = !busy;
  input.disabled = busy;
  byId('example').disabled = busy;
  for (const field of inputs) field.disabled = busy;
}

function clearResult() {
  result = undefined;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  scoreImage.removeAttribute('src');
  scoreImage.hidden = true;
  byId('preview-heading').textContent = 'Score preview';
  byId('preview-meta').textContent = '';
  byId('download').hidden = true;
  byId('toolbar').hidden = true;
  byId('empty').textContent = 'Choose a score or try the example to see which notes the model retains.';
  byId('empty').hidden = false;
  page.replaceChildren();
}

function setFile(file) {
  if (!file || !cancel.hidden) return;
  clearResult();
  if (/\.(mscz|mscx)$/i.test(file.name)) {
    selected = null;
    analyze.disabled = true;
    byId('file-text').textContent = 'Choose a score';
    setStatus('Open this score in MuseScore and choose File → Export → MusicXML. Then open the exported file here.', true);
    return;
  }
  if (!/\.(musicxml|xml|mxl)$/i.test(file.name)) {
    selected = null;
    analyze.disabled = true;
    byId('file-text').textContent = 'Choose a score';
    setStatus('Choose a MusicXML (.musicxml, .xml, or .mxl) score.', true);
    return;
  }
  selected = file;
  byId('file-text').textContent = file.name;
  analyze.disabled = false;
  setStatus('Ready to analyze.');
}

function download(content, filename, type) {
  const link = document.createElement('a');
  const uri = URL.createObjectURL(new Blob([content], { type }));
  link.href = uri;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(uri), 5000);
}

function showPage() {
  const preview = result?.pages[Number(page.value)];
  if (!preview) return;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(new Blob([preview.svg], { type: 'image/svg+xml' }));
  scoreImage.src = previewUrl;
  scoreImage.hidden = false;
}

function display(message) {
  result = message;
  const { noteCount, run, elapsed, pages, renderError } = result;
  const backend = run.runtime.backend === 'webgpu' ? 'WebGPU' : 'WebAssembly';
  byId('preview-heading').textContent = run.sources[0].source_file;
  byId('preview-meta').textContent = noteCount + ' note rows · ' + run.config.paths + ' path(s) per window · ' + backend;
  byId('download').hidden = false;
  byId('toolbar').hidden = pages.length === 0;
  byId('page-control').hidden = pages.length < 2;
  byId('svg').hidden = pages.length === 0;
  page.replaceChildren(...pages.map((view, index) => {
    const option = document.createElement('option');
    option.textContent = 'Measures ' + view.window + ' · page ' + view.page;
    option.value = index;
    return option;
  }));
  scoreImage.hidden = true;
  byId('empty').hidden = pages.length > 0;
  if (!pages.length) byId('empty').textContent = 'The CSV and its note map are available to download.';
  else showPage();
  setStatus(renderError ? 'Analysis complete. ' + renderError : 'Analyzed in ' + elapsed.toFixed(1) + ' s · ' + backend, Boolean(renderError));
  setBusy(false);
}

function createWorker() {
  const instance = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  instance.onmessage = ({ data }) => {
    if (worker !== instance) return;
    if (data.type === 'progress') {
      progress.value = data.fraction;
      setStatus(data.text);
    } else if (data.type === 'result') display(data);
    else {
      setBusy(false);
      setStatus(data.text, true);
    }
  };
  instance.onerror = (event) => {
    if (worker !== instance) return;
    setBusy(false);
    setStatus(event.message || 'The browser could not start the analysis worker.', true);
    instance.terminate();
    worker = undefined;
  };
  return instance;
}

input.addEventListener('change', () => setFile(input.files[0]));
for (const field of inputs) {
  field.addEventListener('change', () => {
    clearResult();
    if (selected) setStatus('Ready to analyze.');
  });
}
drop.addEventListener('dragover', (event) => {
  event.preventDefault();
  if (!input.disabled) drop.classList.add('dragging');
});
drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
drop.addEventListener('drop', (event) => {
  event.preventDefault();
  drop.classList.remove('dragging');
  if (!input.disabled) setFile(event.dataTransfer.files[0]);
});
byId('example').addEventListener('click', async () => {
  const previous = selected;
  try {
    const response = await fetch('./example.musicxml');
    if (!response.ok) throw new Error('The example score could not be loaded.');
    const contents = await response.blob();
    if (selected === previous) setFile(new File([contents], 'two-voices.musicxml'));
  } catch (error) {
    setStatus(error.message, true);
  }
});
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!selected || !cancel.hidden) return;
  clearResult();
  const scoreFile = selected;
  const id = ++request;
  setBusy(true);
  try {
    const file = await scoreFile.arrayBuffer();
    if (id !== request) return;
    const config = {
      paths: Number(byId('paths').value), seed: Number(byId('seed').value),
      measures: byId('measure-range').value.trim().replace(/[–—]/g, '-') || null,
      windowed: byId('windowed').checked, backend: byId('backend').value,
    };
    if (!Number.isSafeInteger(config.seed) || !Number.isSafeInteger(config.paths) || config.paths < 1) {
      throw new Error('Use an integer seed and at least one trajectory.');
    }
    worker ??= createWorker();
    worker.postMessage({ file, name: scoreFile.name, config }, [file]);
  } catch (error) {
    if (id !== request) return;
    setBusy(false);
    setStatus(error.message, true);
  }
});
cancel.addEventListener('click', () => {
  request++;
  worker?.terminate();
  worker = undefined;
  setBusy(false);
  setStatus('Analysis canceled.');
});
page.addEventListener('change', showPage);
byId('csv').addEventListener('click', () => {
  if (result) download(result.files['notes.csv'], 'notes.csv', 'text/csv');
});
byId('bundle').addEventListener('click', () => {
  if (result) download(result.archive, 'note-app-results.zip', 'application/zip');
});
byId('svg').addEventListener('click', () => {
  const view = result?.pages[Number(page.value)];
  if (view) download(view.svg, 'measures-' + view.window + '-page-' + view.page + '.svg', 'image/svg+xml');
});
