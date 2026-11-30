"""Read MusicXML and preserve a link from each encoded event to its source."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from xml.etree import ElementTree as ET

from defusedxml.ElementTree import fromstring

from .encoding import MAX_DURATION, TPQ, Limits, pitch_token

MEI_ID = "{http://www.w3.org/XML/1998/namespace}id"
MUSICXML_SUFFIXES = frozenset({".musicxml", ".xml", ".mxl"})
MUSESCORE_SUFFIXES = frozenset({".mscz", ".mscx"})
SCORE_SUFFIXES = MUSICXML_SUFFIXES | MUSESCORE_SUFFIXES


@dataclass(frozen=True)
class SourceNote:
    part: int
    staff: str
    voice: str
    measure: int
    printed_measure: str
    note: int
    render_id: str


@dataclass
class WrittenNote:
    source: SourceNote
    offset: int
    duration: int
    pitch: int
    midi: int
    meter: tuple[int, int]
    ties: set[str]


@dataclass
class Event:
    onset: int
    pitch: int
    duration: int
    phase: int
    bar_length: int
    numerator: int
    denominator: int
    midi: int
    sources: list[SourceNote]
    note_id: str = ""

    def row(self):
        return (self.onset, self.pitch, self.duration, self.phase, self.bar_length, self.numerator, self.denominator)

    @property
    def measure(self):
        return self.sources[0].measure


@dataclass
class Score:
    score_id: str
    xml: str
    events: list[Event]
    measures: int
    pickup: bool
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Window:
    first: int
    last: int
    events: list[Event]

    @property
    def name(self):
        return f"{self.first}-{self.last}"


def _xml_root(data):
    root = fromstring(data)
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    return root


def unpack_musicxml(data: bytes, compressed: bool) -> bytes:
    if not compressed:
        return data
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        container = _xml_root(archive.read("META-INF/container.xml"))
        rootfiles = container.findall("./rootfiles/rootfile")
        for root in rootfiles:
            target = root.get("full-path")
            if target and (root.get("media-type") == "application/vnd.recordare.musicxml+xml"
                           or target.lower().endswith((".xml", ".musicxml"))):
                entry = archive.getinfo(target)
                if entry.file_size > 64 * 1024 * 1024:
                    raise ValueError("The uncompressed MusicXML file is larger than 64 MiB.")
                return archive.read(entry)
    raise ValueError("The .mxl container has no MusicXML score.")


def _ticks(text: str, divisions: int) -> int:
    value = Fraction(text) * TPQ / divisions
    if value.denominator != 1:
        raise ValueError(f"Duration {text}/{divisions} quarters is outside the {TPQ}-tick grid.")
    return int(value)


def _partwise(root):
    if root.tag == "score-partwise":
        return root
    if root.tag != "score-timewise":
        raise ValueError("Expected a score-partwise or score-timewise MusicXML file.")
    transposed = ET.Element("score-partwise", root.attrib)
    parts = {}
    for child in root:
        if child.tag != "measure":
            transposed.append(child)
            continue
        for part in child.findall("part"):
            part_id = part.attrib["id"]
            if part_id not in parts:
                parts[part_id] = ET.SubElement(transposed, "part", {"id": part_id})
            measure = ET.SubElement(parts[part_id], "measure", child.attrib)
            measure.extend(part)
    return transposed


def _meter(time_node):
    beats = time_node.findall("beats")
    units = [int(unit.text) for unit in time_node.findall("beat-type")]
    if not beats:
        return None
    if len(beats) != len(units) or len(set(units)) != 1:
        raise ValueError("Mixed-denominator meters are outside the model vocabulary.")
    top = sum(int(group) for beat in beats for group in beat.text.split("+"))
    bottom = units[0]
    if not (0 < top <= 32 and 0 < bottom <= 32):
        raise ValueError(f"Meter {top}/{bottom} is outside the model vocabulary.")
    return top, bottom


def _notes_in_part(part, part_index, default_meter):
    divisions = 1
    meter = default_meter
    notes = []
    extents = []
    meters = []
    omitted = defaultdict(int)
    for measure_index, measure in enumerate(part.findall("measure"), start=1):
        printed_measure = measure.get("number", str(measure_index))
        cursor = extent = previous_offset = note_index = 0
        try:
            for item in measure:
                if item.tag == "attributes":
                    divisions = int(item.findtext("divisions", str(divisions)))
                    if divisions <= 0:
                        raise ValueError("MusicXML divisions must be positive.")
                    signatures = [_meter(sig) for sig in item.findall("time")]
                    signatures = set(signatures) - {None}
                    if len(signatures) > 1:
                        raise ValueError("Simultaneous staff meters must agree.")
                    if signatures:
                        meter = signatures.pop()
                elif item.tag in ("backup", "forward"):
                    movement = _ticks(item.findtext("duration", "0"), divisions)
                    cursor += -movement if item.tag == "backup" else movement
                    if cursor < 0:
                        raise ValueError("A backup moves before the start of the measure.")
                    extent = max(extent, cursor)
                elif item.tag == "note":
                    note_index += 1
                    is_chord = item.find("chord") is not None
                    offset = previous_offset if is_chord else cursor
                    previous_offset = offset
                    duration = _ticks(item.findtext("duration", "0"), divisions)
                    if not is_chord:
                        cursor += duration
                    extent = max(extent, offset + duration, cursor)
                    if item.find("rest") is not None:
                        continue
                    if item.find("grace") is not None or duration < TPQ // 16:
                        omitted["grace or shorter than 1/16 quarter"] += 1
                        continue
                    pitch = item.find("pitch")
                    if pitch is None:
                        omitted["unpitched events"] += 1
                        continue
                    alter = Fraction(pitch.findtext("alter", "0"))
                    if alter.denominator != 1:
                        raise ValueError("Microtonal pitch is outside the model vocabulary.")
                    token, midi = pitch_token(pitch.findtext("step", ""), int(alter), int(pitch.findtext("octave", "-1")))
                    render_id = f"app-p{part_index}-m{measure_index}-n{note_index}"
                    item.attrib.pop(MEI_ID, None)
                    item.set("id", render_id)
                    source = SourceNote(
                        part_index, item.findtext("staff", "1"), item.findtext("voice", "1"),
                        measure_index, printed_measure, note_index, render_id,
                    )
                    ties = {tie.get("type") for tie in item.findall("tie")}
                    if not ties:
                        ties = {tie.get("type") for tie in item.findall("./notations/tied")}
                    notes.append(WrittenNote(source, offset, duration, token, midi, meter, ties))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"Part {part_index}, measure {printed_measure}. {exc}") from exc
        nominal = _ticks(str(meter[0] * 4), meter[1])
        extents.append(extent or nominal)
        meters.append(nominal)
    return notes, extents, meters, omitted


def parse_musicxml(data: bytes) -> Score:
    root = _partwise(_xml_root(data))
    parts = root.findall("part")
    first_time = root.find("./part/measure/attributes/time")
    default_meter = (_meter(first_time) if first_time is not None else None) or (4, 4)
    written = []
    lengths = []
    nominal_first = []
    warnings = []
    for part_index, part in enumerate(parts, start=1):
        notes, extents, nominal, omitted = _notes_in_part(part, part_index, default_meter)
        written.extend(notes)
        lengths.append(extents)
        if nominal:
            nominal_first.append(nominal[0])
        warnings.extend(f"Part {part_index} omitted {count} {label}." for label, count in omitted.items())
    if not written:
        raise ValueError("No pitched model events were found in the score.")

    count = max(map(len, lengths))
    extent = [max(part[index] for part in lengths if len(part) > index) for index in range(count)]
    starts = [0]
    for bar_length in extent:
        starts.append(starts[-1] + bar_length)
    pickup = max(0, nominal_first[0] - extent[0])
    unmetered = {
        note.source.measure for note in written
        if note.offset >= _ticks(str(note.meter[0] * 4), note.meter[1])
    }
    written.sort(key=lambda note: (
        starts[note.source.measure - 1] + note.offset, -note.midi, note.source.part, note.source.note,
    ))
    events = []
    open_ties = {}
    for note in written:
        ref = note.source
        onset = starts[ref.measure - 1] + note.offset
        key = (ref.part, ref.staff, ref.voice, note.pitch)
        continuation = "stop" in note.ties or "continue" in note.ties
        prev = open_ties.pop(key, None) if continuation else None
        if prev is not None and prev.onset + prev.duration == onset:
            prev.duration += note.duration
            prev.sources.append(ref)
            event = prev
        else:
            if continuation:
                warnings.append(f"Unmatched tie in part {ref.part}, measure {ref.printed_measure}, voice {ref.voice}.")
            top, bottom = note.meter
            bar_length = _ticks(str(top * 4), bottom)
            phase = -1 if ref.measure in unmetered else note.offset + (pickup if ref.measure == 1 else 0)
            if phase >= bar_length:
                raise ValueError(f"Invalid metrical phase in part {ref.part}, measure {ref.printed_measure}.")
            event = Event(onset, note.pitch, note.duration, phase, bar_length, top, bottom, note.midi, [ref])
            events.append(event)
        if "start" in note.ties or "continue" in note.ties:
            open_ties[key] = event
    for event in events:
        if not 0 < event.duration <= MAX_DURATION:
            ref = event.sources[0]
            raise ValueError(f"Duration exceeds 16 quarters in part {ref.part}, measure {ref.printed_measure}.")

    identity = [
        [event.row(), [[r.part, r.staff, r.voice, r.measure, r.note] for r in event.sources]]
        for event in events
    ]
    score_id = hashlib.sha256(json.dumps([count, identity], separators=(",", ":")).encode()).hexdigest()
    for event in events:
        event.note_id = f"{score_id}:{event.sources[0].render_id}"
    return Score(score_id, ET.tostring(root, encoding="unicode"), events, count, bool(pickup), warnings)


def select_windows(score: Score, limits: Limits, measures: str | None = None, windowed=False, *, training=False):
    first, last = 1, score.measures
    if measures:
        pieces = measures.split("-")
        if len(pieces) not in (1, 2):
            raise ValueError("Use a physical measure range such as 1-8.")
        first, last = int(pieces[0]), int(pieces[-1])
        if not 1 <= first <= last <= score.measures:
            raise ValueError(f"Measure range must be within 1-{score.measures}.")
    measure_limit = limits.measures + int(score.pickup and first == 1)
    windowed = windowed or (not training and last - first + 1 > measure_limit)
    if windowed:
        candidates = []
        start = first
        while start <= last:
            stop = min(last, start + limits.measures - 1 + int(score.pickup and start == 1))
            candidates.append((start, stop))
            if stop == last:
                break
            start += limits.stride
    else:
        if last - first + 1 > measure_limit:
            raise ValueError(
                f"Measures {first}-{last} exceed the model window. "
                f"Select --measures {first}-{first + measure_limit - 1} or use --windowed."
            )
        candidates = [(first, last)]

    windows = []
    for start, stop in candidates:
        events = [event for event in score.events if start <= event.measure <= stop]
        if not events and windowed:
            continue
        if not events:
            raise ValueError(f"Measures {start}-{stop} have no pitched model events.")
        span = events[-1].onset - events[0].onset
        if span > limits.target_quarters * TPQ:
            raise ValueError(
                f"Measures {start}-{stop} span {span / TPQ:g} quarters between note onsets. "
                f"This model supports {limits.target_quarters} quarters. "
                "Select a shorter measure range."
            )
        if training and len(events) > limits.notes:
            raise ValueError(
                f"Measures {start}-{stop} contain {len(events)} events. "
                f"This training profile supports {limits.notes} events per window."
            )
        windows.append(Window(start, stop, events))
    if not windows:
        raise ValueError("The selected measures have no pitched model events.")
    return windows
