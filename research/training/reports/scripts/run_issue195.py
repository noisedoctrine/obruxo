"""Run the matched routing probe bank with resumable rendering and frozen encoders."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace

RESEARCH = Path(__file__).resolve().parents[3]


def features(args):
    from scipy.signal import resample_poly
    import torch
    from issue193_lfo_heads import descriptor
    from issue193_wide_prepare import Features
    from run_mod_discovery_replication import install_lpc, setup

    install_lpc()
    _, model, _, _ = setup(SimpleNamespace(source=args.source, device="cpu", channels_last=True))
    model.load_state_dict(torch.load(args.lfo_run / "best.pt", weights_only=True, map_location="cpu")["model"])
    model.eval().requires_grad_(False)
    clap = Features(SimpleNamespace(output=args.output, checkpoint_root=args.checkpoint_root, device=args.device))

    @torch.inference_mode()
    def encode(mono):
        wave = torch.from_numpy(resample_poly(mono, 160, 147).astype("float32"))[None, None]
        latent = descriptor(model({"audio": wave})["latent"])[0]
        return {"lfonet": latent.half().numpy(), "clap": clap.get(mono[:, None].repeat(2, axis=1))["feature"]}

    return encode


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus", "snapshot", "prior-run", "source", "deps", "lfo-run", "checkpoint-root", "native-site", "output"):
        parser.add_argument("--" + key, required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Render a few families for integration checks")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    sys.path[:0] = [str(RESEARCH / path) for path in ("training", "data_generation", "modelling/frozen_encoder_retrieval")]
    sys.path[:0] = [str(path) for path in (args.source, args.source / "mod_discovery", args.deps)]
    sys.path.append(str(args.native_site))
    import torch
    from issue193_corpus_prepare import read
    from issue195_bank import collect, plan
    from obruxo_training.audit import write_json
    from obruxo_training.surrogate_pilot import Progress

    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    progress = Progress(args.output)
    progress.stage_count = 5
    try:
        manifest_path = args.output / "manifest.json"
        if manifest_path.exists():
            manifest = read(manifest_path)
        else:
            manifest = plan(args, progress)
            if args.smoke:
                manifest["groups"] = {k: rows[:count] for (k, rows), count in zip(manifest["groups"].items(), (5, 1, 1))}
            write_json(manifest_path, manifest)
        if args.plan_only:
            progress.update(progress.total, state="complete", message=str(manifest["counts"]))
            return
        collect(args, manifest, features(args), progress)
        if not args.smoke:
            from issue195_analysis import run_analysis
            from issue195_report import report

            progress.set("Score validation-selected readouts and transfer probes", 1, 5)
            results = run_analysis(args.output, manifest)
            write_json(args.output / "results.json", results)
            report(args.output, results, RESEARCH / "modelling/control_scope/stage_a_controls.jsonl")
        progress.update(progress.total, state="complete")
    except InterruptedError as error:
        progress.update(progress.done, state="stopped", message=str(error))
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    run()
