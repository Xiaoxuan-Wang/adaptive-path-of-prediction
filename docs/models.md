# Note APP model card

All three models belong to the first Transformer Note APP revision. Each bundle pairs the reduction policy with the reconstruction network from the same selected checkpoint. The wheel and browser use the eight-measure model by default. [Download model bundles](https://github.com/Xiaoxuan-Wang/adaptive-path-of-prediction/releases/tag/v0.1.0.dev1)

## Training data

The original 8- and 16-measure models use the Mozart and Beethoven piano sonata collections from the DCML Distant Listening Corpus. Their training split contains 11 Mozart sonatas and 22 Beethoven sonatas. Six further sonatas, three by each composer, provide the validation works for checkpoint selection. The split groups all movements of a sonata together. Those model splits omit Mozart K. 331. The expanded model includes windows from each K. 331 movement and draws from 36 collections. [Distant Listening Corpus](https://dcmlab.github.io/distant_listening_corpus/introduction) · [Expanded corpus sources](../assets/examples/k331/dcml-source.json)

| Model ID | Training windows | Validation window pool | Window construction |
| --- | ---: | ---: | --- |
| `note-transformer-1-w8m` | 3,960 | 825 | Up to 8 written measure labels, step 4, with chunks of up to 128 note events. |
| `note-transformer-1-w16m` | 1,367 | 262 | Complete 16-measure windows in physical score order, step 8, with up to 256 note events. |
| `note-transformer-1-w16m-dlc` | 6,973 | 942 | Complete 16-measure windows in physical score order, step 8, with up to 256 note events. |

The corpus builder reads the note and measure tables, merges tied noteheads, and encodes time at 480 ticks per quarter note. It excludes windows with rhythms or durations outside the encoding or with unresolved ties. It identifies duplicate windows by their musical content, with validation windows taking precedence over training duplicates. The eight-measure build selects Beethoven windows deterministically within each work. The longer build takes windows directly from the same source works, excludes windows above 256 events, and caps the per-work counts at 120 for training and 64 for validation. The [training data manifest](../datasets/manifests/note-app-training.json) records the work IDs in each split, source revisions, file checksums, and the hashes of the resulting datasets and model files.

## Training and checkpoint selection

Both runs used seed `20261125`. The eight-measure run first pretrained the reconstruction network for 4,500 optimizer updates on the eight-measure corpus. It then alternated updates to the two networks. In each cycle, it updated the reduction policy using the reconstruction loss along sampled deletion paths. It then sampled new paths with the updated policy to train the reconstruction network.

The first 16-measure run initialized both networks from the selected eight-measure checkpoint. It adapted reconstruction to the longer windows for 1,500 updates, then resumed alternating updates. The signed relative-onset target range expanded from 64 to 128 quarter notes. The expanded DCML run initialized both networks from the first 16-measure model. It used seed `731130`, 1,100 reconstruction warmup steps, and 192 alternating cycles. [Expanded checkpoint provenance](../assets/examples/k331/provenance.json)

Checkpoint selection used fixed, held-out work samples weighted equally by work. A fixed reconstruction network scored both the learned paths and paired paths sampled by uniform deletion. The selected checkpoint minimized the position-weighted negative log likelihood of the learned paths minus that of the uniform-deletion paths. The original runs sampled the six sonata validation works. The expanded run used ten validation windows from different works.

| Model ID | Selected alternating cycle |
| --- | ---: |
| `note-transformer-1-w8m` | 3,235 |
| `note-transformer-1-w16m` | 2,948 |
| `note-transformer-1-w16m-dlc` | 192 |

## Inputs and model files

The release encodes written pitch spelling, rhythmic position and meter at 480 ticks per quarter note. A physical pickup can precede the first full measure. Every merged tie retains links to its notated noteheads. The reader uses the written order of repeated sections and records very short grace events and unpitched events among its exclusions. Microtones, mixed-denominator meters and timing off the model’s grid generate input errors. The training-profile counts above describe the data used to fit the model. The analysis uses the recorded onset domain and can process denser windows.

ONNX assets support inference. Safetensors assets from the same checkpoint support fine-tuning. The distribution manifest records the joint checkpoint SHA-256 and separate hashes for the reduction and reconstruction networks. The original optimizer checkpoint is used for internal training provenance.

## Data citations and licensing

The source collections are both distributed under CC BY-NC-SA 4.0. Licensing for the Note APP code and pretrained weights is pending.

- Hentschel, Neuwirth, and Rohrmeier (2021). *The Annotated Mozart Sonatas: Score, harmony, and cadence*. [Dataset paper](https://doi.org/10.5334/tismir.63) · [Source snapshot `5337257`](https://github.com/DCMLab/mozart_piano_sonatas/tree/5337257a5318711e6302cfe85c3f1a6ade3c6271) · [Source license](https://github.com/DCMLab/mozart_piano_sonatas/blob/5337257a5318711e6302cfe85c3f1a6ade3c6271/LICENSE)
- Hentschel, Rammos, Neuwirth, Moss, and Rohrmeier (2024). *An annotated corpus of tonal piano music from the long 19th century*. [Dataset paper](https://doi.org/10.18061/emr.v18i1.8903) · [Source snapshot `ea7181b`](https://github.com/DCMLab/beethoven_piano_sonatas/tree/ea7181bff88abc8713257234f7ec4033178c57a9) · [Source license](https://github.com/DCMLab/beethoven_piano_sonatas/blob/ea7181bff88abc8713257234f7ec4033178c57a9/LICENSE)

Cite the software version, the model ID from `run.json`, and the APP paper. [ISMIR 2025 paper](https://infoscience.epfl.ch/entities/publication/2aefdfad-f071-4209-bb6f-c05ac1d8bc57)
