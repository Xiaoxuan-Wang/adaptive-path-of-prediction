# Troubleshoot a run

| Symptom | What to do |
| --- | --- |
| Analysis reports a missing `model.json` | Install the wheel from [Releases](https://github.com/Xiaoxuan-Wang/adaptive-path-of-prediction/releases/tag/v0.1.0.dev1). For source installs, extract a model archive and pass its directory with `--model`. |
| Python refuses to install the wheel | Check `python --version`. Use a Python 3.12 or newer environment. [Install and run the example](first-run.md) |
| A native MuseScore file fails to open | Install MuseScore Studio or export MusicXML. Supply the executable with `--musescore` when needed. On a headless Linux converter that requires a display, try `xvfb-run`. |
| A dense score runs slowly or uses too much memory | Use fewer `--paths` or choose a shorter `--measures` range. `--format csv` skips engraving. |
| A measure range exceeds the target onset span | Choose a shorter range within the model’s 64- or 128-quarter-note target domain. |
| A corpus command reports failed scores | Read `failures.json` and the final counts. Successful outputs are in the chosen directory. Use a new output directory after editing source files. |
| The output directory already exists | Use a new `--out` path. Use `--resume` to continue the same analysis with the same source files, model, options, and runtime. |
| CLI rerun requires a Python CPU record | For browser results, reopen the same source with the model, seed, paths, and range listed in `run.json`. |
| The browser cannot load files from the extracted archive | Start the local launcher. It opens a local HTTP address. |
| The browser chooses WebAssembly | Auto mode uses WebAssembly when WebGPU is unavailable. Run a short excerpt first if analysis is slow. |
| Preflight finds only one work | Include at least two usable works. Inspect the work IDs and exclusions in the preflight printout. |
