"""Warm up reconstruction, then alternate actor and reconstruction updates."""

import json

from .encoding import Limits
from .training_data import prepare_corpus

GAMMA = 0.99
GROUPS = 4
SIBLINGS = 4
CHUNK = 8


def train_command(args):
    limits = Limits(16, 256, 128, 8) if args.long else Limits()
    if not args.check and not args.out:
        raise ValueError("Choose an output directory with --out.")
    corpus, manifest = prepare_corpus(args.source, limits, args.seed, args.musescore)
    if args.check:
        summary = {k: v for k, v in manifest.items() if k != "works"}
        summary["assignments"] = [
            {key: row[key] for key in ("source_file", "work_id", "work_id_source", "split")}
            for row in manifest["works"]
        ]
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if not corpus["train"] or not corpus["validation"]:
            print("Training needs at least two usable works so validation can hold out complete works.")
            return 1
        print("Use CPU for small checks and CUDA for full training. Memory rises with the square of window length.")
        return 0
    if not corpus["train"] or not corpus["validation"]:
        raise ValueError("Training needs at least two usable works. Run train --check for exclusions.")
    if args.steps < 1 or args.warmup_steps < 0 or args.validate_every < 1 or args.learning_rate <= 0:
        raise ValueError("Steps, validation interval, and learning rate must be positive. Warmup can be zero.")
    try:
        from .trainer import train
    except ModuleNotFoundError as exc:
        raise ValueError('Install the training dependencies with pip install "adaptive-path-note[train]".') from exc

    train(corpus, manifest, limits, args)
    return 0
