# Note APP model card

Both model IDs belong to the first Transformer Note APP revision. Each model pairs the reduction policy with the reconstruction network from its selected alternating-training checkpoint.

| Model ID | Context used in training | Selected checkpoint |
| --- | --- | --- |
| `note-transformer-1-w8m` | Up to 8 measures and 128 note events, with relative onset targets within 64 quarters | Cycle 3,235 |
| `note-transformer-1-w16m` | Up to 16 physical measures and 256 note events, stride 8, with relative onset targets within 128 quarters | Cycle 2,948 |

The eight-measure model was trained on symbolic windows derived from the project corpus using a work-level split. The longer model begins from that version and uses its own window construction and validation. The benchmark sections are recorded in the internal checkpoint and data manifests. The browser build uses the eight-measure model by default.

The model uses written pitch spelling, rhythmic position and meter on a 480-tick quarter-note grid. A physical pickup can precede the first full measure. Tied notes become one event, with links to every notated source notehead. The reader analyzes the written order of repeat signs. Very short grace events and unpitched events are listed among excluded score events. Microtones, mixed-denominator meters and timing off the model's grid generate input errors.

The distribution manifest records the training checkpoint SHA-256, selected cycle and separate hashes for the Actor and reconstruction files. ONNX assets support inference. Safetensors assets from the same checkpoint support fine-tuning. The original optimizer checkpoint is used for internal training provenance.

Cite the [ISMIR paper](https://infoscience.epfl.ch/entities/publication/2aefdfad-f071-4209-bb6f-c05ac1d8bc57), the software version and the model ID from `run.json`.
