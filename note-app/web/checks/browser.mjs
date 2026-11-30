import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { readFile, mkdir } from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';

const dist = path.resolve('dist');
const out = path.resolve(process.env.BROWSER_CHECK_OUT || '../../.work/browser-check');
await mkdir(out, { recursive: true });
const server = http.createServer(async (request, response) => {
  const pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
  const file = path.join(dist, pathname === '/' ? 'index.html' : pathname);
  if (!file.startsWith(dist + path.sep)) {
    response.writeHead(404).end();
    return;
  }
  try {
    const mime = {
      '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.mjs': 'text/javascript',
      '.wasm': 'application/wasm', '.json': 'application/json',
    };
    const content = await readFile(file);
    response.writeHead(200, { 'Content-Type': mime[path.extname(file)] || 'application/octet-stream' });
    response.end(content);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));

try {
  const browser = await chromium.launch({
    headless: true,
    args: process.env.CHECK_GPU === '1'
      ? ['--enable-unsafe-webgpu', '--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface']
      : [],
  });
  try {
    const page = await browser.newPage({ acceptDownloads: true, viewport: { width: 1360, height: 940 } });
    page.on('pageerror', (error) => console.error('Page error', error.message));
    page.on('worker', () => console.log('Analysis worker started.'));
    page.on('console', (message) => {
      if (message.type() === 'error') console.error(message.text().slice(0, 900));
    });
    await page.goto('http://127.0.0.1:' + server.address().port);
    if (process.env.CHECK_GPU === '1') {
      console.log('WebGPU adapter', await page.evaluate(async () => {
        const adapter = await navigator.gpu?.requestAdapter();
        return adapter ? { vendor: adapter.info.vendor, architecture: adapter.info.architecture, device: adapter.info.device } : null;
      }));
    }
    if (process.env.CHECK_SCORE) await page.locator('#score-file').setInputFiles(process.env.CHECK_SCORE);
    else await page.getByRole('button', { name: 'Try the example' }).click();
    if (process.env.CHECK_GPU !== '1' || process.env.CHECK_MEASURES) {
      await page.getByText('Analysis options', { exact: true }).click();
    }
    if (process.env.CHECK_GPU !== '1') {
      await page.locator('#backend').selectOption('wasm');
    }
    if (process.env.CHECK_MEASURES) await page.locator('#measure-range').fill(process.env.CHECK_MEASURES);
    await page.getByRole('button', { name: 'Analyze score' }).click();
    await page.waitForFunction(
      () => !document.querySelector('#download').hidden || document.querySelector('#status').classList.contains('error'),
      null,
      { timeout: 150000 },
    );
    const status = await page.locator('#status').textContent();
    console.log(status);
    assert.ok(await page.locator('#download').isVisible(), status);
    assert.ok(await page.locator('#score').isVisible(), status);
    await page.locator('#score').evaluate((image) => image.decode());
    await page.screenshot({ path: path.join(out, 'browser.png'), fullPage: true });
    for (const [name, file] of [['CSV', 'notes.csv'], ['Results ZIP', 'note-app-results.zip'], ['SVG', 'score.svg']]) {
      const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name, exact: true }).click()]);
      await download.saveAs(path.join(out, file));
    }
    const csv = await readFile(path.join(out, 'notes.csv'), 'utf8');
    const lines = csv.trimEnd().split('\n');
    assert.equal(lines[0], 'deletion_rank,retention_score,reconstruction_ce');
    assert.match(lines.at(-1), /^\d+,[.\d]+,$/);
    if (process.env.CHECK_NOTES) assert.equal(lines.length - 1, Number(process.env.CHECK_NOTES));
    console.log('Verified browser exports for ' + (lines.length - 1) + ' notes.');

    const previousName = await page.locator('#file-text').textContent();
    await page.locator('#score-file').setInputFiles({
      name: previousName, mimeType: 'application/xml', buffer: Buffer.from('<invalid'),
    });
    assert.ok(await page.locator('#download').isHidden(), 'Changing input must clear the previous download.');
    await page.getByRole('button', { name: 'Analyze score' }).click();
    await page.waitForFunction(() => document.querySelector('#status').classList.contains('error'));
    assert.ok(await page.locator('#download').isHidden(), 'Failed analysis must not expose an old result.');
    assert.ok(await page.locator('#score').isHidden(), 'Failed analysis must not show an old score.');
  } finally {
    await browser.close();
  }
} finally {
  server.close();
}
