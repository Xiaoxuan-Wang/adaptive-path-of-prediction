# Adaptive Path of Prediction

In a polyphonic passage, the pitches and rhythms of one voice can give clues about what happens in another. Which notes are most useful for reconstructing the rest as the passage is reduced? Xiaoxuan Wang and Martin Rohrmeier introduced Adaptive Path of Prediction, an unsupervised discrete diffusion model, to study this question. [ISMIR 2025 paper](https://infoscience.epfl.ch/entities/publication/2aefdfad-f071-4209-bb6f-c05ac1d8bc57)

A reduction network chooses a note to remove at each step. A reconstruction network predicts the removed music from the notes still present. The two networks learn together so that the reduction keeps notes that help reconstruct the passage as it grows sparser. A note's place in the deletion order records the priority the model assigns to retaining it.

## Transformer Note APP

The first update after the paper replaces its explicit note graph with note tokens that encode pitch, onset, duration, and metrical information. A Transformer uses the time between onsets in its attention. The model still learns to remove one note at a time and reconstruct it from the remaining notes. [Models and weights](docs/models.md)

The release packages the pretrained reduction and reconstruction networks together and organizes score import, analysis, visualization, and custom training around them. The analysis reports each note's deletion position, a retention score from 0 to 1, and the reconstruction cross-entropy for that step. Python and the browser use the same pretrained pair.

The default model uses 11 Mozart and 22 Beethoven piano sonatas from the DCML Distant Listening Corpus. The preview includes two optional 16-measure model bundles. [Model card](docs/models.md) · [Download the private preview](https://github.com/Xiaoxuan-Wang/adaptive-path-of-prediction/releases/tag/v0.1.0.dev1)

## See and hear Mozart K. 331

The score shows the opening eight measures of Mozart’s Piano Sonata No. 11. Larger, darker red halos mark notes that the model tends to retain until later, averaged over 128 sampled deletion paths. Click the score to open the full-size SVG.

[![First eight measures of Mozart K. 331 with red halos showing the model’s mean note retention ranks](assets/examples/k331/Mozart-K331-note-retention.png)](assets/examples/k331/Mozart-K331-note-retention.svg)

The four recordings use the same tempo and note timings. Each reduction plays only the specified fraction of the highest-ranked notes.

| Recording | Notes retained |
| --- | ---: |
| [Original](assets/examples/k331/01-original.wav) | 106 |
| [Top 75%](assets/examples/k331/02-top75.wav) | 80 |
| [Top 50%](assets/examples/k331/03-top50.wav) | 53 |
| [Top 25%](assets/examples/k331/04-top25.wav) | 27 |

This example uses `note-transformer-1-w16m-dlc`, fine-tuned on 6,973 complete 16-measure windows from 36 collections in the DCML Distant Listening Corpus. The training data include windows from all three movements of K. 331. [Example score](assets/examples/k331/theme.musicxml) · [Example provenance](assets/examples/k331/provenance.json) · [Corpus sources](assets/examples/k331/dcml-source.json)

The recordings use Alexander Holm’s Salamander Grand Piano samples. [Samples](https://github.com/Tonejs/audio/tree/master/salamander) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

## Analyze a score

Download the wheel and `note-app-examples.zip` from the [private preview](https://github.com/Xiaoxuan-Wang/adaptive-path-of-prediction/releases/tag/v0.1.0.dev1). Extract the examples in the same directory as the wheel. The wheel includes the default inference model and requires Python 3.12 or newer.

```bash
python -m pip install ./adaptive_path_note-0.1.0.dev1-py3-none-any.whl
note-app --version
note-app analyze two-voices.musicxml --out results
```

The bundled example produces ten rows in `results/notes.csv`, a note map, and an engraved SVG. Replace `two-voices.musicxml` with your own MusicXML, MXL, or MuseScore file. Native MuseScore files need MuseScore Studio installed. [Install and run the example](docs/first-run.md) · [Command reference](docs/commands.md)

For the browser interface, download and extract `note-app-browser.zip` from the preview. Open the launcher, then select **Try the example** and **Analyze score**. The browser accepts MusicXML and MXL. [Open the browser preview](docs/browser.md)

## Analyze a corpus

```bash
note-app analyze ./scores --out corpus-results --format csv
note-app rerun corpus-results/run.json --out repeated-results
```

Pass a file, a directory, or a [score manifest](docs/training.md#prepare-scores-and-check-the-split). Long ranges are analyzed in overlapping windows. Use `--measures` for a physical measure range. The batch summary gives the number of successful scores, failed scores, and completed windows. Use `--resume` with the same inputs and settings to reuse completed scores. [Read the outputs](docs/csv.md) · [Troubleshooting](docs/troubleshooting.md)

In Python, `note_app.analyze("score.musicxml")` returns a result with the three-column `.notes` DataFrame, `.note_map`, `.run` and `.visualizations`.

## Train on your own scores

```bash
python -m pip install "./adaptive_path_note-0.1.0.dev1-py3-none-any.whl[train]"
note-app train ./scores --check
note-app train ./scores --out my-model
note-app analyze score.musicxml --model my-model/model --out custom-results
```

Training warms up reconstruction and then alternates reconstruction and reduction updates. Assign the same `work_id` to all movements or editions of a composition, then inspect the work assignments in preflight. [Run a small training example](docs/training.md)

## Citation and releases

Xiaoxuan Wang and Martin Rohrmeier. *Adaptive Path of Prediction: An Unsupervised Method for Modeling Note-Level Informational Hierarchy of Polyphony*. ISMIR 2025, 565–572. [Paper and citation](https://infoscience.epfl.ch/entities/publication/2aefdfad-f071-4209-bb6f-c05ac1d8bc57)

The reproduction entry point for the original graph model is being verified.

A future Edge APP will encode relations and reduce edges in a separate package. The packages will share the corpus and source-event schema. [Software changelog](CHANGELOG.md)
