"""Load local MusicXML and convert MuseScore files when needed."""

import json
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .model_files import sha256
from .score import MUSESCORE_SUFFIXES, SCORE_SUFFIXES, parse_musicxml, unpack_musicxml


@dataclass(frozen=True)
class InputFile:
    path: Path
    work_id: str | None = None


def input_files(source):
    source = Path(source).resolve()
    if source.is_dir():
        files = sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in SCORE_SUFFIXES)
        return [InputFile(path) for path in files]
    if source.suffix.lower() == ".json":
        entries = json.loads(source.read_text())["scores"]
        return [InputFile((source.parent / entry["file"]).resolve(), entry.get("work_id")) for entry in entries]
    return [InputFile(source)]


def find_musescore(executable=None):
    if executable:
        program = shutil.which(str(executable))
    else:
        names = ("musescore4", "MuseScore4", "musescore", "mscore")
        program = next((path for name in names if (path := shutil.which(name))), None)
        possible = [Path("/Applications/MuseScore 4.app/Contents/MacOS/mscore")]
        if platform.system() == "Windows":
            base = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            possible += sorted(base.glob("MuseScore*/bin/MuseScore*.exe"), reverse=True)
        if not program:
            program = next((str(path) for path in possible if path.is_file()), None)
    if not program:
        raise ValueError(
            "MuseScore Studio is needed for .mscz and .mscx. "
            "Install it, pass --musescore /path/to/MuseScore, or export MusicXML from MuseScore."
        )
    return Path(program).resolve()


def _convert(path, executable):
    program = find_musescore(executable)
    env = os.environ.copy()
    if platform.system() == "Linux" and not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        version = subprocess.run([str(program), "--version"], capture_output=True, check=True, text=True, env=env, timeout=25)
        with tempfile.TemporaryDirectory(prefix="note-app-") as scratch:
            target = Path(scratch) / "score.musicxml"
            subprocess.run(
                [str(program), "-o", str(target), str(path)],
                capture_output=True, check=True, text=True, env=env, timeout=120,
            )
            return target.read_bytes(), {"name": "MuseScore Studio", "version": (version.stdout or version.stderr).strip()}
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout or "").strip().splitlines()
        detail = details[-1] if details else f"Exit status {exc.returncode}"
        raise ValueError(f"MuseScore conversion failed for {path.name}. {detail}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"MuseScore conversion timed out for {path.name}.") from exc


def read_score(path: Path, musescore=None):
    if path.suffix.lower() not in SCORE_SUFFIXES:
        raise ValueError(f"Unsupported score format {path.suffix!r}.")
    source = path.read_bytes()
    converter = None
    if path.suffix.lower() in MUSESCORE_SUFFIXES:
        xml, converter = _convert(path, musescore)
    else:
        xml = unpack_musicxml(source, path.suffix.lower() == ".mxl")
    return parse_musicxml(xml), {
        "source_file": str(path),
        "source_sha256": sha256(source),
        "musicxml_sha256": sha256(xml),
        "converter": converter,
    }
