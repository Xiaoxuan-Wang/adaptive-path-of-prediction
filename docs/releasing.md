# Make a release candidate

1. Verify the source checkpoints and choose the paired model directories. Each model directory includes `model.json`, both ONNX graphs and both Safetensors files.
2. Install the editable package and build requirements. Build and hash the wheel and model archives.
3. Test the wheel in a clean environment with its bundled model. Analyze the included score and open the CSV, map, and SVG.
4. Build the static web folder from the same model ID and hash. Exercise WebAssembly and a hardware WebGPU browser. Check the README paper and software links against the planned release.
5. Attach the wheel, model archives, browser archive, examples, and hashes to the private preview. Confirm the project’s code, weight, data and dependency distribution terms before a public release.

```bash
python -m pip install -e './note-app[train]' hatchling
python note-app/tools/build_release.py /path/to/note-transformer-1-w8m \
  --long-model /path/to/note-transformer-1-w16m \
  --additional-model /path/to/note-transformer-1-w16m-dlc \
  --browser-dir note-app/web/dist \
  --out release-files
```

`release-files/sha256.json` identifies each artifact by content. The wheel carries the default ONNX pair. The model archives contain their matching training tensors and can be used offline. The browser archive uses the same default model as the wheel. [Browser notices](../note-app/web/third-party/README.md)
