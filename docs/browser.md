# Open the browser preview

Download `note-app-browser.zip` from the [private preview](https://github.com/Xiaoxuan-Wang/adaptive-path-of-prediction/releases/tag/v0.1.0.dev1) and extract the complete archive. Use **Open Note APP.command** on macOS or **Open Note APP.cmd** on Windows with Python 3 installed. On Linux, or as a launcher fallback, open a terminal in the extracted directory and run `python3 launch-browser.py`. The launcher prints the local address and opens it in your browser. Leave it running while you analyze.

1. Select **Try the example** and **Analyze score**. The example yields ten rows.
2. Download **CSV** for the three scores, **SVG** for the current engraving, or **Results ZIP** for the CSV with its note map and run settings.
3. Load your own MusicXML or MXL. For a native MuseScore file, export MusicXML from MuseScore. Use **Analysis options** to choose a measure range, seed, path count, or compute mode.

Long ranges use overlapping windows. The score is processed on this device. Auto compute tries WebGPU with a WebAssembly fallback and reports the selected path. [Interpret the results](csv.md) · [Troubleshoot the browser](troubleshooting.md)

The score view shows the relative order of deletion within the selected window. Gray notes have no rank in that window. The same note can have different ranks in overlapping windows. Halos can overlap on adjacent noteheads in dense passages. Use the CSV and its note map to check a specific note's rank.

## Build a local copy

Install Node.js 18 or newer and the local Python package. Provide the verified directory with both ONNX graphs and `model.json`.

```bash
python -m pip install -e ./note-app
cd note-app/web
npm ci
npm run build -- /path/to/note-transformer-1-w8m
python -m http.server --bind 127.0.0.1 --directory dist 8000
```

Open [the local preview](http://127.0.0.1:8000). A build includes its default model, runtime, score reader, engraver, and third-party notices. It runs on a static HTTPS host or localhost.

The browser verifies both ONNX digests before inference. The archive records the model, score checksum, and actual execution backend. Use the original score and those settings to repeat a browser analysis.

For a browser smoke check, install Chromium with `npx playwright install chromium` and run `npm run test:browser`. Use `CHECK_GPU=1` to try WebGPU on the test machine. [ONNX Runtime WebGPU guide](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html) · [MuseScore MusicXML guide](https://handbook.musescore.org/file-management/working-with-musicxml-files)
