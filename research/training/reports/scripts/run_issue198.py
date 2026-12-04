"""Run the matched one pass Vital LFO routing comparison."""
import argparse
from pathlib import Path
import sys

RESEARCH = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(RESEARCH / name) for name in ("data_generation", "training", "modelling/frozen_encoder_retrieval")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "output", "checkpoint-root", "native-site"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--limits", type=int, nargs=3, default=(3800, 650, 900), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seconds", type=int, default=10800)
    parser.add_argument("--rounds", type=int, default=35)
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--feature-device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 10800 or min(args.limits) < 1:
        parser.error("Use a positive dataset size and at most three hours of training")
    sys.path.append(str(args.native_site.resolve()))

    import torch
    from issue193_corpus_prepare import read, renderer
    from issue198_data import scan, split
    from obruxo_training.audit import write_json
    from obruxo_training.surrogate_pilot import Progress

    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    progress = Progress(args.output)
    progress.stage_count = 5
    try:
        scan_path = args.output / "scan.json"
        if not scan_path.exists():
            write_json(scan_path, scan(args.corpus, progress))
        folds = split(read(scan_path)["rows"], args.limits)
        write_json(args.output / "split.json", folds)
        from issue198_prepare import prepare, request
        from issue198_fit import fit
        from issue198_score import score

        with renderer(args.output, args.workers, request_for=request) as render:
            records = prepare(args, folds, render, progress)
        trained = fit(args, records, progress)
        with renderer(args.output, args.workers, request_for=request) as render:
            score(args, records, trained, render, progress)
        progress.update(progress.total, state="complete")
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    main()
