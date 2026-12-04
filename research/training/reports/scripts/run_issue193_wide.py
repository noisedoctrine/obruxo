"""Qualify and train the three-arm real Vital modulation experiment."""
import argparse
import sys
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(RESEARCH / name) for name in ("data_generation", "training", "modelling/frozen_encoder_retrieval")]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("corpus", "snapshot", "output", "checkpoint-root", "native-site"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--phase", choices=("qualify", "all"), default="all")
    parser.add_argument("--device", choices=("xpu", "cpu"), default="xpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--train-seconds", type=int, default=10800)
    parser.add_argument("--block-seconds", type=int, default=240)
    args = parser.parse_args()
    if not 1 <= args.train_seconds <= 10800 or args.block_seconds < 1 or args.views < 1:
        parser.error("invalid training clock, round duration or training views")
    sys.path.append(str(args.native_site.resolve()))

    from obruxo_training.audit import write_json
    from obruxo_training.surrogate_pilot import Progress
    from issue193_corpus_prepare import read, renderer
    from issue193_wide_data import membership, request
    from issue193_wide_prepare import collect

    args.output.mkdir(parents=True, exist_ok=True)
    progress = Progress(args.output)
    progress.stage_count = 5
    try:
        plan_path = args.output / "membership.json"
        if not plan_path.exists():
            write_json(plan_path, membership(args.corpus, args.snapshot, progress))
        plan = read(plan_path)
        with renderer(args.output, args.workers, request_for=request) as render:
            data, qualification = collect(args, plan, render, progress, holdouts=True)
            if args.phase == "all":
                sufficient = (qualification.get("test", {}).get("audible_groups", 0) >= 40
                              and qualification.get("dev", {}).get("audible_groups", 0) >= 30
                              and qualification.get("test", {}).get("empty", 0) >= 8)
                if not sufficient:
                    raise RuntimeError("Qualified holdouts did not meet the run card's routed and route-free coverage")
                training, _ = collect(args, plan, render, progress, holdouts=False)
                if len(training["train"]) <= 1000:
                    raise RuntimeError("At most 1,000 matched training examples survived native QA")
                from issue193_wide_train import fit
                fit(args, {**data, "train": training["train"]}, render, progress)
        progress.update(progress.total, state="complete", message=args.phase)
    except InterruptedError as error:
        progress.update(progress.done, state="stopped", message=str(error))
        raise
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    run()
