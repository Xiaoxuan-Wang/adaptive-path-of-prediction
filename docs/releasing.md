# Make a release candidate

1. Verify the source checkpoints and choose the paired model directories. Each model directory includes `model.json`, both ONNX graphs and both Safetensors files.
2. Install the editable package and build requirements. Build and hash the wheel and model archives.
3. Test the wheel in a clean environment without setting $NOTE_APP_MODEL$. Analyze a score and reopen the exported CSV, map and SVG.
4. Build the static web folder from the same model ID and hash. Exercise WebAssembly and a hardware WebGPU browser. Check the README paper and software links against the planned release.
5. Confirm the project license and permission for the code, data, weights and bundled dependencies. Use the agreed GitHub repository, attach the files to the release and publish the matching static web build.

```bash
python -m pip install -e './note-app[train]' hatchling
python note-app/tools/build_release.py /path/to/note-transformer-1-w8m \
  --long-model /path/to/note-transformer-1-w16m \
  --out release-files
```

`release-files/sha256.json` identifies each artifact by content. The wheel carries the default ONNX pair. The model archives contain their matching training tensors and can be used offline. Model bundles are separate from the source repository.
