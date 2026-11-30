# Note APP command reference

## Analyze scores

`note-app analyze SOURCE --out DIRECTORY` accepts a score, a directory, or a JSON manifest with a `scores` array. Use `--help` with any command to list its options.

| Option | Default and effect |
| --- | --- |
| `--model DIRECTORY` | Use the paired model bundled with the wheel. Pass the extracted directory of an optional model bundle to use it instead. |
| `--measures START-END` | Use the full score. Ranges use physical measure positions starting at 1. A written pickup can be the first physical measure. |
| `--windowed` | Force overlapping windows. Long ranges automatically use overlapping windows. |
| `--paths N` | Sample one complete trajectory per window. Larger values average the score colors over more trajectories and add CSV rows for each path. |
| `--seed N` | Use 337130. Seeds determine the random streams for the requested paths. |
| `--format {both,csv,svg}` | Save both CSV and SVG output. CSV-only runs skip engraving. |
| `--musescore EXECUTABLE` | Look for MuseScore in common install locations or on the PATH. Used for native MuseScore input. |
| `--resume` | Reuse completed scores with the same input files, model, runtime, and options. Choose a fresh output directory for any changes. |

The default model uses windows of up to eight full measures with stride four. The two long models use up to sixteen with stride eight. A pickup can accompany the first window. Inference accepts dense windows regardless of note count, with smaller reconstruction batches for larger windows. The note counts in the model card describe the training profiles. The onset target ranges are 64 and 128 quarter notes respectively. Dense windows can take longer and use more memory. Use a shorter measure range when needed.

The summary reports scores and completed windows. A partial batch still writes successful results and `failures.json`, and exits with status 1. Overlapping windows produce multiple rows for some source notes.

## Replay a Python run

`note-app rerun results/run.json --out repeat` uses the recorded inputs and settings from a Python CPU run. It checks the input digests, model manifest, and software and runtime versions. Use `--model` or `--musescore` to point to the recorded model or converter in another location. Repeat a browser run from its original score and settings. [Output and replay details](csv.md)

## Train a model

`note-app train SOURCE --check` prints the work assignments, exclusions, and window counts. Use `--out DIRECTORY` to train.

| Option | Default and effect |
| --- | --- |
| `--long` | Train with 8 measures, stride 4, and up to 128 note events. The long profile uses 16, 8, and 256 respectively. |
| `--steps N` | Run 4,000 alternating updates after warmup. |
| `--warmup-steps N` | Run 1,000 steps of reconstruction warmup before the alternating updates. |
| `--learning-rate RATE` | Use 0.00002 as the default rate. |
| `--validate-every N` | Validate every 50 steps. |
| `--seed N` | Use 20261125 for the split and training randomness. |
| `--device {auto,cpu,cuda}` | Automatically select a supported device. |
| `--init-model DIRECTORY` | Start with locally initialized networks. Point to an extracted model bundle with Safetensors to fine-tune it. |
| `--resume` | Resume the same training command and output directory. |
| `--musescore EXECUTABLE` | Supply a converter path for native MuseScore files. |

[Run a complete small training example](training.md)
