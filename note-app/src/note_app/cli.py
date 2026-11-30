"""Command line entry point."""

import argparse
import sys

from . import __version__
from .analysis import analyze, rerun
from .sampling import DEFAULT_SEED


def main(argv=None):
    parser = argparse.ArgumentParser(prog="note-app", description="Analyze note retention in a symbolic score.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    analysis = commands.add_parser("analyze", help="Analyze a score, directory, or score manifest.")
    analysis.add_argument("source")
    analysis.add_argument("--out", required=True)
    analysis.add_argument("--model", help="Directory containing a verified pair of model files.")
    analysis.add_argument("--paths", type=int, default=1)
    analysis.add_argument("--seed", type=int, default=DEFAULT_SEED)
    analysis.add_argument("--measures", help="One-indexed physical measure range, for example 1-8.")
    analysis.add_argument("--windowed", action="store_true", help="Use overlapping windows. Long ranges are windowed automatically.")
    analysis.add_argument("--resume", action="store_true", help="Resume with the same inputs, model, and options.")
    analysis.add_argument("--format", choices=("both", "csv", "svg"), default="both")
    analysis.add_argument("--musescore", help="Path to the MuseScore Studio executable.")
    repeat = commands.add_parser("rerun", help="Reproduce an analysis from run.json.")
    repeat.add_argument("record")
    repeat.add_argument("--out", required=True)
    repeat.add_argument("--model")
    repeat.add_argument("--musescore")
    training = commands.add_parser("train", help="Check a corpus and train the paired models.")
    training.add_argument("source")
    training.add_argument("--out")
    training.add_argument("--check", action="store_true")
    training.add_argument("--musescore")
    training.add_argument("--init-model")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--steps", type=int, default=4000)
    training.add_argument("--warmup-steps", type=int, default=1000)
    training.add_argument("--learning-rate", type=float, default=2e-5)
    training.add_argument("--validate-every", type=int, default=50)
    training.add_argument("--seed", type=int, default=20261125)
    training.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    training.add_argument("--long", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            from .training import train_command

            return train_command(args)
        if args.command == "analyze":
            result = analyze(
                args.source, out=args.out, model=args.model, paths=args.paths, seed=args.seed,
                measures=args.measures, windowed=args.windowed, output_format=args.format,
                musescore=args.musescore, resume=args.resume,
            )
        else:
            result = rerun(args.record, args.out, args.model, args.musescore)
        requested = len(result.run["sources"])
        failed = len(result.failures)
        windows = sum(len(source.get("scopes", ())) for source in result.run["sources"])
        print(f"Analyzed {requested - failed}/{requested} scores in {windows} windows. "
              f"{failed} failed. Wrote {len(result.rows)} note rows to {args.out}.")
        for source in result.run["sources"]:
            for scope in source.get("scopes", []):
                if "render_error" in scope:
                    print(f"{source['source_file']}: {scope['render_error']}", file=sys.stderr)
        for failed in result.failures:
            print(f"{failed['source_file']}: {failed['error']}", file=sys.stderr)
        return 1 if failed else 0
    except KeyboardInterrupt:
        print("note-app: interrupted. Use --resume for an existing analysis or training checkpoint.", file=sys.stderr)
        return 130
    except (ValueError, OSError, KeyError, ImportError) as exc:
        print(f"note-app: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
