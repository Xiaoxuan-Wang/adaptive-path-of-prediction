"""Use the Python score parser and CSV writer inside the browser worker."""

import hashlib
import io
import json
import zipfile
from dataclasses import asdict

from note_app import __version__
from note_app.csv_output import csv_bytes
from note_app.encoding import Limits
from note_app.render import overlay_svg
from note_app.sampling import path_seed
from note_app.score import parse_musicxml, select_windows, unpack_musicxml


def read_score(data, file_name, config_json, limits_json):
    sources = bytes(data.to_py())
    xml = unpack_musicxml(sources, file_name.lower().endswith(".mxl"))
    score = parse_musicxml(xml)
    config = json.loads(config_json)
    limits = Limits(**json.loads(limits_json))
    windows = []
    for window in select_windows(score, limits, config["measures"], config["windowed"]):
        windows.append({
            "name": window.name,
            "first": window.first,
            "last": window.last,
            "events": [
                {"row": event.row(), "note_id": event.note_id, "sources": [asdict(source) for source in event.sources]}
                for event in window.events
            ],
            "seeds": [
                path_seed(config["seed"], score.score_id, window.name, i)
                for i in range(1, config["paths"] + 1)
            ],
        })
    return json.dumps({
        "xml": score.xml,
        "software_version": __version__,
        "score_id": score.score_id,
        "source_sha256": hashlib.sha256(sources).hexdigest(),
        "musicxml_sha256": hashlib.sha256(xml).hexdigest(),
        "windows": windows,
        "warnings": score.warnings,
    })


def add_halos(svg, scores_json):
    scores = json.loads(scores_json)
    result, found = overlay_svg(svg, scores, dim_unscored=True)
    return json.dumps({"svg": result, "missing": sorted(set(scores) - found)})


def format_csv(rows_json):
    return csv_bytes(json.loads(rows_json)).decode()


def bundle(files_json):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in json.loads(files_json).items():
            archive.writestr(name, value)
    return stream.getvalue()
