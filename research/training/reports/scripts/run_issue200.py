"""Run one preselected Issue 200 experiment in a new output directory."""
import argparse
import json
from pathlib import Path
import sys

EXPERIMENTS = ("assignments", "components", "temporal", "paired-edits", "shared-source")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--presets", nargs=3, type=int, default=(3000, 400, 500),
                        metavar=("TRAIN", "VALIDATION", "TEST"))
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--feature-device", default="cpu")
    parser.add_argument("--repeat-presets", type=int, default=48)
    args = parser.parse_args()
    if min(*args.presets, args.rounds, args.updates, args.patience) < 1 or args.repeat_presets < 0:
        parser.error("Counts must be positive")
    args.workspace, args.output = args.workspace.resolve(), args.output.resolve()
    launcher_files = {"worker.log", "worker-errors.log", "worker.pid", "monitor.pid", "monitor-errors.log"}
    if args.output.exists() and any(p.name not in launcher_files for p in args.output.iterdir()):
        parser.error("Choose a new output directory to keep run protocols and render ledgers independent")
    research = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(research / name) for name in ("data_generation", "training", "modelling/frozen_encoder_retrieval")]
    sys.path.append(str(Path.home() / "miniforge3/envs/obruxo-data-generation/Lib/site-packages"))
    import torch
    from obruxo_training.surrogate_pilot import Progress
    from obruxo_training.audit import write_json
    from issue193_corpus_prepare import renderer
    from issue193_corpus_data import request
    from issue193_wide_data import request as wide_request

    args.corpus = args.workspace / "datasets/presetshare/raw/presetshare_files/data"
    args.prior = args.workspace / "tmp/issue198-routing"
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "protocol.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    progress = Progress(args.output)
    progress.stage_count = 5
    progress.set("Freeze family membership", 1, 1)
    torch.set_num_threads(4)
    try:
        if args.experiment == "temporal":
            from issue200_temporal import run
        elif args.experiment in ("components", "paired-edits"):
            from issue200_graph import run
        else:
            from issue200_interventions import run
        with renderer(args.output, args.workers, request_for=wide_request if args.experiment == "temporal" else request) as native:
            def render(jobs):
                if (args.output / "stop.request").is_file():
                    raise InterruptedError("Stop requested")
                waves = native(jobs)
                progress.failures += sum(w is None for w in waves)
                return waves
            run(args, render, progress)
        from issue200_report import export
        export(args)
        progress.update(progress.total, state="complete")
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise
    finally:
        (args.output / "feature-input.wav").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
