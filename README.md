# Adaptive Path of Prediction

Note APP ranks the notes in a symbolic score by how late the model keeps them during reduction. Open a MusicXML or MuseScore file to obtain a three-column table and an annotated score. The browser version also runs the pretrained model on your device.

## Analyze a score

Install the release wheel, which includes the default pair of inference models. The development build uses the wheel below.

```bash
python -m pip install /path/to/adaptive_path_note-0.1.0.dev0-py3-none-any.whl
note-app analyze score.musicxml --out results
```

Open `results/notes.csv` or the SVG in `results/`. MusicXML (`.musicxml`, `.xml`, `.mxl`) works directly. To analyze `.mscz` or `.mscx`, install [MuseScore Studio](https://musescore.org/) and run the same command with your MuseScore file. If the converter is outside your PATH, add `--musescore /path/to/MuseScore`.

The browser interface accepts MusicXML and MXL, including MusicXML exported from MuseScore. Select **Try the example**, then **Analyze score** to run without supplying a file. The interface displays the score, the compute backend and the CSV, SVG and result ZIP downloads. [Build the browser preview](docs/browser.md)

## Analyze a corpus

```bash
note-app analyze ./scores --out corpus-results --format csv
note-app rerun corpus-results/run.json --out repeated-results
```

Pass a file, a directory, or a JSON manifest containing an array named `scores`. Each manifest entry has a `file` and can include a `work_id` for grouping editions. Directories are processed in path order. Add `--resume` to reuse completed scores from an interrupted batch. Reports include failed inputs and the note and trajectory identities for each CSV row. See the [field definitions and notebook](docs/csv.md).

In Python, `note_app.analyze("score.musicxml")` returns a result with the three-column `.notes` DataFrame, `.note_map`, `.run` and `.visualizations`.

## Train on your own scores

```bash
python -m pip install "/path/to/adaptive_path_note-0.1.0.dev0-py3-none-any.whl[train]"
note-app train ./scores --check
note-app train ./scores --out my-model
note-app analyze score.musicxml --model my-model/model --out custom-results
```

Training warms up the reconstruction model and then alternates reconstruction and reduction updates. Validation holds out complete works. The [training guide](docs/training.md) covers hardware, fine-tuning, model selection and resume.

## Paper and model history

Xiaoxuan Wang and Martin Rohrmeier. *Adaptive Path of Prediction: An Unsupervised Method for Modeling Note-Level Informational Hierarchy of Polyphony*. ISMIR 2025, 565–572. [Paper and citation](https://infoscience.epfl.ch/entities/publication/2aefdfad-f071-4209-bb6f-c05ac1d8bc57)

- **ISMIR 2025** describes the original graph representation and note deletion. The reproduction entry point for that model is being verified.
- **Transformer Note APP** is the first model update after the paper. It uses note tokens and relative timing attention to generate a deletion trajectory. The model card lists the supported context and weights for this version. [Models](docs/models.md)

A future Edge APP will encode relations and reduce edges in a separate package. The packages will share the corpus and source-event schema. [Software changelog](CHANGELOG.md)
