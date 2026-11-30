# Train and fine-tune Note APP

Prepare a directory of MusicXML or MuseScore files. The preflight scans scores, reports exclusions and shows the number and size of usable windows. Native MuseScore conversion on a headless Linux host may use Xvfb. Run the same Note APP command under xvfb-run when your installation needs a virtual display. At least two distinct works are needed for a held-out validation set. Use a `scores` manifest to give editions of the same composition the same `work_id`.

```bash
note-app train ./scores --check
note-app train ./scores --device cuda --out my-run
```

The default profile uses 8-measure windows with a four-measure stride and up to 128 events per window. The long profile, selected with `--long`, uses 16 measures, stride 8 and up to 256 events. The length of the attention input affects memory use. Use a short run on CPU to check file and device setup.

```bash
note-app train ./scores --device cpu --warmup-steps 1 --steps 2 --validate-every 1 --out smoke
```

The smoke run verifies the workflow. Fit a model with sufficient data and schedule length and inspect validation per work. Training settings include `--steps`, `--warmup-steps`, `--learning-rate`, `--validate-every` and `--seed`. After warmup, Actor updates use discounted position-weighted reconstruction cost and a sibling-trajectory baseline. The updated Actor then generates fresh paths to train reconstruction. Model selection minimizes mean weighted held-out reconstruction loss across validation works.

To fine-tune, add `--init-model ./pretrained-model` with the full paired Safetensors bundle. The initial model's onset range must match the selected training profile. To resume, repeat the original command with `--resume`. The checkpoint stores both networks, both optimizers, the random streams, the schedule position and the best validation snapshot.

A completed run contains `model/`, `MODEL.md`, `corpus.json`, `config.json`, `validation.json` and `checkpoint.pt`. Use `--model my-run/model` with `note-app analyze`.
