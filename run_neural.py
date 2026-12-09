"""Command-line entry point for Jaxon's CS450 neural-network workspace."""

import argparse
from pathlib import Path
import sys

from src.neural_workflow import run_neural_workflow


DEFAULT_PREPROCESSING_DIRECTORY = Path(__file__).resolve().parent.parent / "shawyan_preprocessing_handoff"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("DEMO", "GOEMOTIONS"), default="GOEMOTIONS")
    input_options = parser.add_mutually_exclusive_group()
    input_options.add_argument("--preprocessing-dir", type=Path, help="Shawyan's fitted preprocessing and reduced NPZ folder (default: sibling handoff folder).")
    input_options.add_argument("--data-dir", type=Path, help="Alternative train/validation/test.jsonl folder; fits new preprocessing.")
    input_options.add_argument("--official-data", action="store_true", help="Explicitly download official data and fit new preprocessing instead of using the handoff.")
    parser.add_argument("--epochs", type=int, choices=range(1, 21), default=None)
    parser.add_argument("--author", default="Jaxon_Hill")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--check-data-only", action="store_true", help="Validate data/features without Torch or model training.")
    parser.add_argument("--show-charts", action="store_true")
    parser.add_argument("--reduced-lr", action="store_true", help="Also run the existing reduced-feature LR control.")
    parser.add_argument("--final-test", action="store_true", help="Use only after the group's preprocessing/settings are fixed.")
    arguments = parser.parse_args()

    # Resolve caller-supplied paths before the workflow temporarily enters the repo.
    data_directory = arguments.data_dir.resolve() if arguments.data_dir is not None else None
    output_directory = arguments.output_dir.resolve()
    preprocessing_directory = arguments.preprocessing_dir
    use_default_handoff = arguments.mode == "GOEMOTIONS" and data_directory is None and not arguments.official_data
    if preprocessing_directory is None and use_default_handoff:
        preprocessing_directory = DEFAULT_PREPROCESSING_DIRECTORY
    if preprocessing_directory is not None:
        preprocessing_directory = preprocessing_directory.resolve()
    try:
        run_neural_workflow(mode=arguments.mode, data_directory=data_directory,
                            preprocessing_directory=preprocessing_directory,
                            epochs=arguments.epochs, author=arguments.author,
                            output_directory=output_directory, final_test=arguments.final_test,
                            check_data_only=arguments.check_data_only, show_charts=arguments.show_charts,
                            reduced_lr=arguments.reduced_lr)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"Neural workflow: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
