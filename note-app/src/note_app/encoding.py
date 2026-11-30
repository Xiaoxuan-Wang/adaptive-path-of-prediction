"""The physical-time representation of the released Transformer models."""

from dataclasses import dataclass

TPQ = 480
MAX_DURATION = 16 * TPQ
GEOMETRY_QUARTERS = 64
HEADS = ("coarse", "fine", "pitch", "duration")
TIME, PITCH, DURATION, PHASE, BAR_LENGTH, NUMERATOR, DENOMINATOR = range(7)
PITCH_STEPS = {step: i for i, step in enumerate("CDEFGAB")}
SEMITONES = (0, 2, 4, 5, 7, 9, 11)
ALTERATIONS = (0, 1, 2, -1, -2)
NPITCH = 9 * len(PITCH_STEPS) * len(ALTERATIONS)
ENCODING_VERSION = "note-physical-time-480-v1"


@dataclass(frozen=True)
class Limits:
    measures: int = 8
    notes: int = 128
    target_quarters: int = 64
    stride: int = 4


def pitch_token(step: str, alter: int, octave: int) -> tuple[int, int]:
    if step not in PITCH_STEPS or alter not in ALTERATIONS or not 0 <= octave <= 8:
        raise ValueError(f"Unsupported written pitch {step} (alter {alter}, octave {octave})")
    index = PITCH_STEPS[step]
    midi = 12 * (octave + 1) + SEMITONES[index] + alter
    return (octave * 7 + index) * 5 + ALTERATIONS.index(alter), midi
