# Train and fine-tune Note APP

## Prepare scores and check the split

Provide MusicXML, MXL, or native MuseScore files. Use a manifest to assign a common `work_id` to every movement or edition of a composition. Relative paths are resolved from the manifest location. Each distinct `work_id` stays in one split.

```json
{
  "scores": [
    {"file": "sonata/movement-I.musicxml", "work_id": "sonata"},
    {"file": "sonata/movement-II.musicxml", "work_id": "sonata"},
    {"file": "rondo.musicxml", "work_id": "rondo"}
  ]
}
```

With directory input, matching MusicXML work titles, work numbers and composers are grouped. Files without work titles use the encoded score ID. An explicit manifest takes precedence. Preflight lists each file’s work ID, how it was assigned, the split, and any exclusions. Check these assignments before training a model for research. The corpus needs at least two usable work groups.

```bash
note-app train my-corpus.json --check
note-app train my-corpus.json --device cuda --out my-run
```

The training profiles use 8 measures, stride 4, and up to 128 events, or 16 measures, stride 8, and up to 256 events with `--long`. The attention input affects memory use. To train from a native MuseScore file on headless Linux, install the converter and use `xvfb-run` if it needs a display.

## Run the included training example

Download the wheel from [Releases](https://github.com/Xiaoxuan-Wang/adaptive-path-of-prediction/releases/tag/v0.1.0.dev1) and extract `note-app-examples.zip` alongside it. Its `training.json` groups two small independent example scores.

```bash
python -m pip install "./adaptive_path_note-0.1.0.dev1-py3-none-any.whl[train]"
note-app train training.json --check
note-app train training.json --device cpu --warmup-steps 1 --steps 2 --validate-every 1 --out smoke
note-app analyze two-voices.musicxml --model smoke/model --out smoke-results
```

Preflight reports one training work and one validation work. The short run exercises model export and analysis. Fit a research model with more data and steps. After warmup, Actor updates use discounted position-weighted reconstruction cost and a sibling-trajectory baseline. The updated Actor generates fresh paths to train reconstruction. Model selection uses mean weighted reconstruction loss across validation works. [Training options](commands.md#train-a-model)

## Fine-tune, resume, and inspect the output

To fine-tune, add `--init-model ./pretrained-model` with the full paired Safetensors bundle. The initial model's onset range must match the selected training profile. To resume, repeat the original command with `--resume`. The checkpoint stores both networks, both optimizers, the random streams, the schedule position and the best validation snapshot.

A completed run contains `model/`, `MODEL.md`, `corpus.json`, `config.json`, `validation.json` and `checkpoint.pt`. Use `--model my-run/model` with `note-app analyze`.
