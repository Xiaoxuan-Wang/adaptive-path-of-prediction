"""Build local release files from verified paired model directories."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from note_app.model_files import DEFAULT_MODEL_ID, GRAPH_NAMES, TRAINING_NAMES, file_sha256, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("default_model", type=Path)
    parser.add_argument("--long-model", type=Path)
    parser.add_argument("--additional-model", action="append", type=Path, default=[])
    parser.add_argument("--browser-dir", type=Path, help="Prebuilt browser folder using the default model.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1]
    models = [read_manifest(args.default_model, training=True)]
    if args.long_model:
        models.append(read_manifest(args.long_model, training=True))
    models.extend(read_manifest(path, training=True) for path in args.additional_model)
    weights, metadata = models[0]
    if metadata["model_id"] != DEFAULT_MODEL_ID:
        parser.error(f"The wheel's default model must be {DEFAULT_MODEL_ID}.")
    if len({manifest["model_id"] for _, manifest in models}) != len(models):
        parser.error("Model IDs must be unique within the release.")
    if args.browser_dir:
        if not all((args.browser_dir / file).is_file() for file in ("index.html", "launch-browser.py")):
            parser.error("Build the browser folder before packaging it.")
        _, browser_model = read_manifest(args.browser_dir / "model")
        if browser_model != metadata:
            parser.error("The browser and wheel must use the same default model.")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="note-app-release-", dir=out.parent) as scratch:
        source = Path(scratch)
        shutil.copytree(package / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "assets"))
        shutil.copy2(package / "pyproject.toml", source)
        assets = source / "src" / "note_app" / "assets" / metadata["model_id"]
        assets.mkdir(parents=True)
        for name in ("model.json", *GRAPH_NAMES):
            shutil.copy2(weights / name, assets / name)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", str(source), "-w", str(out)], check=True)

    for directory, manifest in models:
        model_id = manifest["model_id"]
        with zipfile.ZipFile(out / f"{model_id}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=4) as bundle:
            for name in ("model.json", *GRAPH_NAMES, *TRAINING_NAMES):
                bundle.write(directory / name, f"{model_id}/{name}")
    if args.browser_dir:
        shutil.make_archive(str(out / "note-app-browser"), "zip", args.browser_dir)
    examples = package.parent / "datasets" / "examples"
    with zipfile.ZipFile(out / "note-app-examples.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in ("two-voices.musicxml", "cadence.musicxml", "training.json"):
            bundle.write(examples / name, name)
    files = {file.name: file_sha256(file) for file in sorted(out.iterdir())}
    (out / "sha256.json").write_text(json.dumps(files, indent=2) + "\n")


if __name__ == "__main__":
    main()
