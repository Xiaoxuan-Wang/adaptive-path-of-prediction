"""Build work-level train and validation sets from MusicXML or MuseScore."""

import hashlib
import json
from unicodedata import normalize

from defusedxml.ElementTree import fromstring

from .analysis import INPUT_ERRORS
from .input_files import input_files, read_score
from .score import select_windows


def musicxml_work_id(xml):
    root = fromstring(xml)
    title = normalized_text(root.findtext("./work/work-title"))
    if not title:
        return None
    number = normalized_text(root.findtext("./work/work-number"))
    composers = sorted({
        normalized_text(node.text)
        for node in root.findall("./identification/creator[@type='composer']")
        if node.text and node.text.strip()
    })
    return "musicxml:" + json.dumps([title, number, composers], ensure_ascii=False, separators=(",", ":"))


def normalized_text(text):
    return " ".join(normalize("NFC", text or "").casefold().split())


def prepare_corpus(source, limits, seed, musescore=None):
    candidates = []
    skipped = []
    score_works = {}
    seen = set()
    for item in input_files(source):
        try:
            score, info = read_score(item.path, musescore)
            inferred_work = musicxml_work_id(score.xml) if not item.work_id else None
            work_id = item.work_id or inferred_work or score.score_id
            assigned = score_works.setdefault(score.score_id, work_id)
            if assigned != work_id:
                raise ValueError(f"Identical scores have conflicting work IDs {assigned} and {work_id}.")
            if score.score_id in seen:
                raise ValueError("Duplicate normalized score.")
            seen.add(score.score_id)
            windows = [
                window for window in select_windows(score, limits, windowed=True, training=True)
                if len(window.events) > 1
            ]
            if not windows:
                raise ValueError("Training needs a window with at least two pitched events.")
            info["work_id_source"] = (
                "manifest" if item.work_id else "musicxml_work" if inferred_work else "score_id"
            )
            candidates.append((work_id, score.score_id, info, windows))
        except INPUT_ERRORS as exc:
            skipped.append({"source_file": str(item.path), "reason": str(exc)})
    key = lambda work: hashlib.sha256(f"{seed}:{work}".encode()).digest()
    works = sorted({work for work, *_ in candidates}, key=key)
    val_count = max(1, round(len(works) * 0.2)) if len(works) > 1 else 0
    val_works = set(works[:val_count])
    corpora = {"train": [], "validation": []}
    manifest = {"schema_version": 1, "works": [], "excluded": skipped}
    for work, score_id, info, windows in candidates:
        split = "validation" if work in val_works else "train"
        record = {**info, "work_id": work, "score_id": score_id, "split": split, "windows": []}
        for window in windows:
            rows = [event.row() for event in window.events]
            corpora[split].append((work, rows))
            record["windows"].append({"measures": window.name, "notes": len(rows)})
        manifest["works"].append(record)

    note_counts = [len(rows) for items in corpora.values() for _, rows in items]
    manifest.update({
        "distinct_works": len(works),
        "train_works": len(works) - val_count,
        "validation_works": val_count,
        "train_windows": len(corpora["train"]),
        "validation_windows": len(corpora["validation"]),
        "window_note_range": [min(note_counts), max(note_counts)] if note_counts else [],
    })
    return corpora, manifest
