"""Compare five editable Vital routing predictors on native corpus presets."""
import argparse
from pathlib import Path
import sys

RESEARCH = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(RESEARCH / name) for name in ("data_generation", "training", "modelling/frozen_encoder_retrieval")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "output", "checkpoint-root", "native-site"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--phase", choices=("prepare", "train", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--empty-train", type=int, default=112)
    ap.add_argument("--views", type=int, default=28)
    ap.add_argument("--feature-device", default="xpu")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--seconds", type=int, default=10800)
    ap.add_argument("--block-seconds", type=int, default=240)
    ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args()
    if not 1 <= args.seconds <= 10800 or args.block_seconds < 1 or args.patience < 1:
        ap.error("training deadline must be within three hours, with positive block duration and patience")
    sys.path.append(str(args.native_site.resolve()))

    from issue193_corpus_data import scan
    from issue193_corpus_prepare import prepare, read, renderer
    from obruxo_training.audit import write_json
    from obruxo_training.surrogate_pilot import Progress

    args.output.mkdir(parents=True, exist_ok=True)
    progress = Progress(args.output)
    progress.stage_count = 5
    try:
        scan_path = args.output / "scan.json"
        if not scan_path.exists():
            rows, counts = scan(args.corpus, progress)
            write_json(scan_path, {"rows": rows, "counts": counts})
        with renderer(args.output, args.workers) as render:
            data = prepare(args, read(scan_path), render, progress)
            if args.phase in ("train", "all"):
                from issue193_corpus_train import fit_and_test
                fit_and_test(args, data, render, progress)
        progress.update(progress.total, state="complete", message=args.phase)
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    main()
