"""Regression checks for the note/score and public output contracts."""

import csv
import io
import json
import os
from pathlib import Path

import pytest

from note_app.analysis import analyze, rerun
from note_app.csv_output import csv_bytes
from note_app.encoding import Limits
from note_app.input_files import read_score
from note_app.model_files import sha256
from note_app.score import parse_musicxml, select_windows

EXAMPLE = Path(__file__).resolve().parents[2] / "datasets" / "examples" / "two-voices.musicxml"


def test_score_pickup_tie_and_meter():
    score, _ = read_score(EXAMPLE)
    assert len(score.events) == 10
    assert len({note.note_id for note in score.events}) == 10
    assert score.pickup and score.measures == 3
    assert [event.phase for event in score.events if event.measure == 1] == [960, 960]
    tie, = [event for event in score.events if len(event.sources) > 1]
    assert tie.duration == 960
    assert [ref.measure for ref in tie.sources] == [2, 3]
    assert all(event.numerator == 2 for event in score.events if event.measure == 3)
    assert [event.note_id for event in parse_musicxml(EXAMPLE.read_bytes()).events] == [event.note_id for event in score.events]
    assert len(select_windows(score, Limits(), "2-2")[0].events) == 6


def test_csv_remains_a_three_column_numeric_table():
    rendered = csv_bytes([(1, 0.25, 8.9), (2, 0.75, None)])
    rows = list(csv.reader(io.StringIO(rendered.decode())))
    assert rows == [
        ["deletion_rank", "retention_score", "reconstruction_ce"],
        ["1", "0.25", "8.9"],
        ["2", "0.75", ""],
    ]


@pytest.mark.skipif("NOTE_APP_TEST_MODEL" not in os.environ, reason="Set the path to a paired ONNX model.")
def test_batch_partial_success_seed_and_resumed_result(tmp_path):
    valid = tmp_path / "valid.musicxml"
    valid.write_bytes(EXAMPLE.read_bytes())
    broken = tmp_path / "broken.musicxml"
    broken.write_text("<not-valid")
    selection = tmp_path / "corpus.json"
    selection.write_text(json.dumps({"scores": [{"file": broken.name}, {"file": valid.name, "work_id": "piece"}]}))
    model = os.environ["NOTE_APP_TEST_MODEL"]
    out = tmp_path / "result"
    result = analyze(selection, out=out, model=model, paths=2, output_format="both")
    csv_result = (out / "notes.csv").read_bytes()
    assert len(result.rows) == 20 and len(result.failures) == 1
    assert sum(ce is None for _, _, ce in result.rows) == 2
    assert all(row["work_id"] == "piece" for row in result.note_map)
    assert json.loads((out / "note-map.json").read_text())["csv_sha256"] == sha256(csv_result)
    assert any("note-app-retention" in svg for svg in result.visualizations.values())
    analyze(selection, out=out, model=model, paths=2, output_format="both", resume=True)
    assert (out / "notes.csv").read_bytes() == csv_result
    rerun(out / "run.json", tmp_path / "rerun")
    assert (tmp_path / "rerun/notes.csv").read_bytes() == csv_result
