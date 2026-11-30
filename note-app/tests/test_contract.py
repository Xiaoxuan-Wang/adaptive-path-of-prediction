"""Regression checks for the note/score and public output contracts."""

import csv
import io
import json
import os
from pathlib import Path
from xml.etree import ElementTree

import pytest

from note_app.analysis import analyze, rerun
from note_app.cli import main
from note_app.csv_output import csv_bytes
from note_app.encoding import Limits
from note_app.input_files import read_score
from note_app.model_files import sha256
from note_app.render import overlay_svg
from note_app.score import parse_musicxml, select_windows
from note_app.training_data import prepare_corpus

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


def test_window_preview_differentiates_context_from_scored_notes():
    svg = """<svg xmlns="http://www.w3.org/2000/svg">
      <svg viewBox="0 0 800 600"><g>
        <g class="note" id="scored"><use href="#E0A4" transform="translate(100,200)"/></g>
        <g class="note" id="context"><use href="#E0A4" transform="translate(400,200)"/></g>
      </g></svg>
    </svg>"""
    result, found = overlay_svg(svg, {"scored": 0.6}, dim_unscored=True)
    notes = {node.get("id"): node for node in ElementTree.fromstring(result).iter() if node.get("id")}
    assert found == {"scored"}
    assert notes["scored"].get("opacity") is None
    assert float(notes["context"].get("opacity")) < 1
    assert "note-app-retention" in result


def test_analysis_accepts_dense_windows_and_splits_long_ranges():
    score, _ = read_score(EXAMPLE)
    small_profile = Limits(measures=2, notes=4, target_quarters=64, stride=1)
    windows = select_windows(score, small_profile, measures="2-3")
    assert len(windows[0].events) == 8
    windows = select_windows(score, Limits(measures=1, notes=4, target_quarters=64, stride=1))
    assert [window.name for window in windows] == ["1-2", "2-2", "3-3"]
    with pytest.raises(ValueError, match="training profile supports 4 events"):
        select_windows(score, small_profile, measures="2-3", training=True)


def test_training_groups_musicxml_movements_and_respects_explicit_ids(tmp_path):
    source = EXAMPLE.read_text()
    for name, pitch in (("first", "C"), ("second", "D"), ("other", "F")):
        title = "A different work" if name == "other" else "Sonata in A"
        text = source.replace(
            "<score-partwise version=\"4.0\">",
            f'<score-partwise version="4.0"><work><work-title>{title}</work-title></work>',
        ).replace("<step>C</step>", f"<step>{pitch}</step>", 1)
        assert "<work-title>" in text
        (tmp_path / f"{name}.musicxml").write_text(text)
    _, manifest = prepare_corpus(tmp_path, Limits(), 337130)
    groups = {Path(row["source_file"]).stem: row for row in manifest["works"]}
    assert manifest["distinct_works"] == 2
    assert groups["first"]["work_id"] == groups["second"]["work_id"]
    assert groups["first"]["split"] == groups["second"]["split"]
    assert groups["first"]["work_id_source"] == "musicxml_work"
    selection = tmp_path / "corpus.json"
    selection.write_text(json.dumps({
        "scores": [{"file": f"{name}.musicxml", "work_id": name} for name in groups],
    }))
    _, explicit = prepare_corpus(selection, Limits(), 337130)
    assert explicit["distinct_works"] == 3
    assert all(row["work_id_source"] == "manifest" for row in explicit["works"])


def test_cli_gives_browser_record_a_replay_diagnostic(tmp_path, capsys):
    record = tmp_path / "run.json"
    record.write_text(json.dumps({
        "schema_version": 1, "config": {"sampler": "xorshift32-v1"}, "runtime": {"backend": "wasm"},
    }))
    assert main(["rerun", str(record), "--out", str(tmp_path / "repeat")]) == 2
    assert "CLI rerun requires a Python CPU run record" in capsys.readouterr().err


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
    views = {path.name: path.read_bytes() for path in out.glob("*.svg")}
    with pytest.raises(ValueError, match="Resume requires the same"):
        analyze(selection, out=out, model=model, paths=2, measures="2-2", output_format="both", resume=True)
    assert {path.name: path.read_bytes() for path in out.glob("*.svg")} == views
    assert (out / "notes.csv").read_bytes() == csv_result
    rerun(out / "run.json", tmp_path / "rerun")
    assert (tmp_path / "rerun/notes.csv").read_bytes() == csv_result
    assert main(["analyze", str(selection), "--model", model, "--out", str(tmp_path / "cli")]) == 1
