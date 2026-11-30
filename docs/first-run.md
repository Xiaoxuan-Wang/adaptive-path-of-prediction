# Run your first analysis

The [v0.1.0.dev1 private preview](https://github.com/Xiaoxuan-Wang/adaptive-path-of-prediction/releases/tag/v0.1.0.dev1) includes a wheel with the default model, optional model bundles, a prebuilt browser archive, and sample scores.

## Open in a browser

Extract `note-app-browser.zip` and open its launcher. Select **Try the example** and **Analyze score**. The score appears with red note-retention halos, and you can download the CSV, SVG, or results ZIP. [Browser instructions](browser.md)

## Run the command-line example

Install [Python 3.12 or newer](https://www.python.org/downloads/). Download the wheel and extract `note-app-examples.zip` beside it. Use a fresh environment if you already work with other Python projects.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install ./adaptive_path_note-0.1.0.dev1-py3-none-any.whl
.venv/bin/note-app --version
.venv/bin/note-app analyze two-voices.musicxml --out results
```

On Windows, PowerShell uses `py -3.12 -m venv .venv`, `.\.venv\Scripts\python.exe`, and `.\.venv\Scripts\note-app.exe` with the same arguments. The wheel has been exercised on Linux and Apple Silicon macOS. The Windows commands are provided for standard Python installations.

The example produces one window, ten note rows, `notes.csv`, `note-map.json`, `run.json`, and an engraved SVG. The CSV has three columns. Use the note map to connect individual rows to the notation. [Read a worked output row](csv.md#follow-a-row-back-to-the-score)

## Analyze your own score

Substitute a MusicXML, XML, or MXL file. The Python CLI also accepts native MuseScore files when MuseScore Studio is installed. The browser uses the MusicXML exported by MuseScore.

```bash
note-app analyze "my score.musicxml" --out my-results
note-app analyze "my score.musicxml" --measures 9-16 --out excerpt-results
note-app analyze ./scores --windowed --format csv --out corpus-results
```

For these commands, activate the environment or replace `note-app` with its path above. Long ranges use overlapping windows. [Options and limits](commands.md) · [Troubleshooting](troubleshooting.md)
