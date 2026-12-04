"""Screen the native corpus without extracting training features."""
# ruff: noqa: E402
from argparse import ArgumentParser
from pathlib import Path
import sys

research = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(research / name) for name in ("data_generation", "training")]

from issue193_corpus_data import scan
from obruxo_training.audit import write_json
from obruxo_training.surrogate_pilot import Progress

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    progress = Progress(args.output)
    progress.stage_count = 5
    rows, counts = scan(args.corpus, progress)
    write_json(args.output / "scan.json", {"rows": rows, "counts": counts})
    progress.update(progress.total, state="complete", message="Corpus screen")
