"""Analyze scores with one consistent API for notebooks and the CLI."""

import json
import os
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree.ElementTree import ParseError

import onnxruntime as ort
from filelock import FileLock, Timeout
from defusedxml.common import DefusedXmlException

from . import __version__
from .csv_output import CSV_COLUMNS, csv_bytes
from .inference import Inference
from .input_files import InputFile, input_files, read_score
from .model_files import default_model, file_sha256, sha256
from .render import engrave
from .sampling import DEFAULT_SEED, SAMPLER, path_seed
from .score import select_windows

INPUT_ERRORS = (ValueError, OSError, ParseError, DefusedXmlException, zipfile.BadZipFile, KeyError)


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def write_atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _input_digest(path):
    try:
        return file_sha256(path)
    except OSError:
        return None


def _analysis_cache(output, resume, config, model, runtime, items):
    has_files = any(path.name != ".analysis.lock" for path in output.iterdir())
    if has_files and not resume:
        raise ValueError(f"{output} already contains files. Use a new directory or --resume.")
    cache = output / ".completed"
    identity_file = output / ".analysis-run.json"
    inputs = [(str(item.path), item.work_id, _input_digest(item.path)) for item in items]
    identity = {"sha256": sha256(json_bytes([__version__, config, model, runtime, inputs]))}
    if has_files:
        if not identity_file.is_file() or json.loads(identity_file.read_bytes()) != identity:
            raise ValueError(
                "Resume requires the same input files, analysis options, model, and runtime. "
                "Use a new output directory for a new analysis."
            )
    else:
        write_atomic(identity_file, json_bytes(identity))
    cache.mkdir(exist_ok=True)
    return cache, [digest for _, _, digest in inputs]


@dataclass
class AnalysisResult:
    rows: list
    note_map: list
    run: dict
    failures: list
    visualizations: dict

    @property
    def notes(self):
        """A DataFrame with the same three columns as notes.csv."""
        import pandas as pd

        return pd.DataFrame.from_records(self.rows, columns=CSV_COLUMNS).astype({
            "deletion_rank": "int64",
            "retention_score": "float64",
            "reconstruction_ce": "float64",
        })


def _item_results(score, windows, item, engine, paths, seed, output_format):
    rows = []
    mapping = []
    visualizations = {}
    scopes = []
    for window in windows:
        scope_id = window.name
        events = window.events
        count = len(events)
        inputs = [event.row() for event in events]
        scopes.append({"window_id": scope_id, "first_measure": window.first, "last_measure": window.last, "notes": count})
        total = [0.0] * count
        for trajectory in range(1, paths + 1):
            rng = path_seed(seed, score.score_id, scope_id, trajectory)
            order, loss = engine.trajectory(inputs, rng)
            for rank, (index, ce) in enumerate(zip(order, loss, strict=True), start=1):
                event = events[index]
                retention = (rank - 0.5) / count
                total[index] += retention
                rows.append((rank, retention, ce))
                mapping.append({
                    "work_id": item.work_id or score.score_id,
                    "score_id": score.score_id,
                    "source_file": str(item.path),
                    "note_id": event.note_id,
                    "source_ref": asdict(event.sources[0]),
                    "merged_from": [asdict(source) for source in event.sources],
                    "window_id": scope_id,
                    "path_id": trajectory,
                    "terminal": rank == count,
                })
        if output_format in ("svg", "both"):
            scores = {
                source.render_id: value / paths
                for event, value in zip(events, total, strict=True) for source in event.sources
            }
            try:
                pages, renderer = engrave(score, scores)
            except ValueError as exc:
                if output_format == "svg":
                    raise
                scopes[-1]["render_error"] = str(exc)
                continue
            scopes[-1]["renderer"] = renderer
            for page_number, svg in enumerate(pages, start=1):
                visualizations[f"measures-{scope_id}-page-{page_number}.svg"] = svg
    return {"rows": rows, "mapping": mapping, "visualizations": visualizations, "scopes": scopes}


def _analyze(
    source=None, *, out=None, model=None, paths=1, seed=DEFAULT_SEED,
    measures=None, windowed=False, output_format="both", musescore=None, resume=False,
    _record=None,
):
    """Analyze a file, a directory, or a JSON manifest with a scores array."""
    if paths < 1:
        raise ValueError("Choose at least one trajectory.")
    if output_format not in ("csv", "svg", "both"):
        raise ValueError("Choose csv, svg, or both.")
    engine = Inference(model or default_model())
    config = {
        "seed": seed, "paths": paths, "measures": measures, "windowed": windowed,
        "format": output_format, "sampler": SAMPLER,
        "musescore": str(Path(musescore).resolve()) if musescore and Path(musescore).is_file() else musescore,
    }
    if _record:
        if engine.manifest != _record["model"] or __version__ != _record["software_version"]:
            raise ValueError("The rerun requires the recorded model and software version.")
        if ort.__version__ != _record["runtime"]["onnxruntime"]:
            raise ValueError("The rerun requires the recorded ONNX Runtime version.")
        items = [InputFile(Path(item["source_file"]), item["requested_work_id"]) for item in _record["sources"]]
    else:
        items = input_files(source)
    if not items:
        raise ValueError("No supported scores were found.")

    output = Path(out).resolve() if out else None
    cache = None
    expected_inputs = None
    runtime = {"onnxruntime": ort.__version__, "backend": "CPUExecutionProvider", "threads": 2}
    if output:
        cache, expected_inputs = _analysis_cache(output, resume, config, engine.manifest, runtime, items)

    result = AnalysisResult([], [], {
        "schema_version": 1, "csv_schema_version": 1, "software_version": __version__,
        "model": engine.manifest, "model_directory": str(engine.directory), "config": config,
        "runtime": runtime, "sources": [],
    }, [], {})
    for index, item in enumerate(items):
        record = {"source_file": str(item.path), "requested_work_id": item.work_id}
        result.run["sources"].append(record)
        try:
            score, file_info = read_score(item.path, musescore)
            if expected_inputs is not None and file_info["source_sha256"] != expected_inputs[index]:
                raise ValueError(f"Input changed during this analysis. Start a new run for {item.path}.")
            if _record:
                original = _record["sources"][index]
                for field in ("source_sha256", "musicxml_sha256", "converter"):
                    if field in original and file_info[field] != original[field]:
                        raise ValueError(f"Input changed since the recorded run. {item.path}")
            record.update(file_info, score_id=score.score_id, warnings=score.warnings)
            windows = select_windows(score, engine.limits, measures, windowed)
            cached = None
            if cache:
                fingerprint = sha256(json_bytes([file_info, item.work_id, engine.manifest, config, runtime, __version__]))
                cached = cache / f"{fingerprint}.json"
            if cached and cached.is_file():
                content = json.loads(cached.read_bytes())
            else:
                content = _item_results(score, windows, item, engine, paths, seed, output_format)
                if cached:
                    write_atomic(cached, json_bytes(content))
            result.rows.extend(content["rows"])
            result.note_map.extend(content["mapping"])
            record.update(status="completed", scopes=content["scopes"])
            for filename, svg in content["visualizations"].items():
                prefix = "" if len(items) == 1 else f"{index + 1:03d}-{item.path.stem}-"
                result.visualizations[prefix + filename] = svg
        except INPUT_ERRORS as exc:
            record.update(status="failed", error=str(exc))
            result.failures.append({"source_file": str(item.path), "work_id": item.work_id, "error": str(exc)})

    for line, mapping in enumerate(result.note_map, start=1):
        mapping["csv_row"] = line
    if output:
        if output_format in ("csv", "both"):
            data = csv_bytes(result.rows)
            write_atomic(output / "notes.csv", data)
            write_atomic(output / "note-map.json", json_bytes({
                "schema_version": 1, "csv_sha256": sha256(data), "rows": result.note_map,
            }))
        for name, svg in result.visualizations.items():
            write_atomic(output / name, svg.encode())
        if len(items) > 1 or result.failures or (output / "failures.json").exists():
            write_atomic(output / "failures.json", json_bytes(result.failures))
        write_atomic(output / "run.json", json_bytes(result.run))
    return result


def analyze(
    source=None, *, out=None, model=None, paths=1, seed=DEFAULT_SEED,
    measures=None, windowed=False, output_format="both", musescore=None, resume=False,
    _record=None,
):
    """Analyze a file, directory, or JSON manifest with a scores array."""
    options = dict(
        out=out, model=model, paths=paths, seed=seed, measures=measures, windowed=windowed,
        output_format=output_format, musescore=musescore, resume=resume, _record=_record,
    )
    if not out:
        return _analyze(source, **options)
    output = Path(out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(output / ".analysis.lock", timeout=0):
            return _analyze(source, **options)
    except Timeout as exc:
        raise ValueError(f"Another analysis is writing to {output}.") from exc


def rerun(record_path, out, model=None, musescore=None):
    record = json.loads(Path(record_path).read_text())
    if record["schema_version"] != 1 or record["config"]["sampler"] != SAMPLER:
        raise ValueError("Unsupported run record.")
    if record["runtime"].get("backend") != "CPUExecutionProvider":
        raise ValueError("CLI rerun requires a Python CPU run record. Repeat a browser run from its score and recorded settings.")
    cfg = record["config"]
    return analyze(
        out=out, model=model or record["model_directory"], seed=cfg["seed"], paths=cfg["paths"],
        measures=cfg["measures"], windowed=cfg["windowed"], output_format=cfg["format"],
        musescore=musescore or cfg["musescore"], _record=record,
    )
