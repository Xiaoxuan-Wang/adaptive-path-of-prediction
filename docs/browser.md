# Build the browser preview

Install Node.js 18 or newer and the local Python package. Provide the verified directory with both ONNX graphs and `model.json`.

```bash
python -m pip install -e ./note-app
cd note-app/web
npm ci
npm run build -- /path/to/note-transformer-1-w8m
python -m http.server --bind 127.0.0.1 --directory dist 8000
```

Open [the local preview](http://127.0.0.1:8000). The build runs on a static HTTPS host or localhost. It includes the model, ONNX Runtime Web, the score reader and the engraver. User inputs are read by a background worker on the device.

The model verifies both ONNX digests before inference. Auto compute tries WebGPU, with a WebAssembly fallback, and displays the selected execution path. The results ZIP contains the CSV, row-level mapping and run configuration. Individual engraved SVG pages are available in the score view. MuseScore users can choose **File → Export → MusicXML** in the desktop application before opening the score.

For a browser smoke check, install Chromium with `npx playwright install chromium` and run `npm run test:browser`. Use `CHECK_GPU=1` to try WebGPU on the test machine. [ONNX Runtime WebGPU guide](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html) · [MuseScore MusicXML guide](https://handbook.musescore.org/file-management/working-with-musicxml-files)
