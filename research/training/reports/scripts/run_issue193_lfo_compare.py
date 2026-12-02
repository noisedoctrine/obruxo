"""Compare 1501-sample, editable grid and W8D16 filter-modulation predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

RESEARCH = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(RESEARCH / name) for name in ("data_generation", "training", "modelling/frozen_encoder_retrieval")]


def prep_paper(args, frozen, progress):
    import torch
    from obruxo_training.trainer import atomic_torch_save
    from issue193_lfo_heads import descriptor

    source = torch.load(args.ddsp_run / "inputs.pt", weights_only=True, map_location="cpu")["dataset"]
    cached = args.output / "ddsp-features.pt"
    if cached.exists():
        encoded = torch.load(cached, weights_only=True, map_location="cpu")
    else:
        progress.set("Cache the reproduced LFO-net audio features", sum(len(v["phase"]) for v in source.values()), 2)
        encoded, count = {}, 0
        with torch.no_grad():
            for fold, rows in source.items():
                latent, reference = [], []
                for start in range(0, len(rows["phase"]), 4):
                    if (args.output / "stop.request").exists():
                        raise InterruptedError("Worker stop requested")
                    result = frozen({"audio": rows["audio"][start:start + 4]})
                    latent.append(descriptor(result["latent"]).cpu())
                    reference.append(torch.stack([result[key] for key in ("add_lfo", "sub_lfo", "env")], dim=1).cpu())
                    count += len(latent[-1])
                    progress.update(count)
                encoded[fold] = {"features": torch.cat(latent), "reference": torch.cat(reference)}
        atomic_torch_save(cached, encoded)
    return {fold: {**source[fold], **encoded[fold]} for fold in source}


def audio_loss(synth, loss, data, indices, curve):
    from run_mod_discovery_replication import render

    original = data["reference"][indices]
    y = render(synth, {k:data[k][indices] for k in ("f0_hz", "phase_hat", "q_0to1")},
               {"add_lfo": original[:, 0], "sub_lfo": curve, "env": original[:, 2]}, "phase_hat")
    return loss(y, data["audio"][indices])


def native_arrays(rows):
    import numpy as np
    import torch
    return {k: torch.from_numpy(np.stack([row[k] for row in rows])) for k in ("features", "target")}


def paper_metrics(model_runs, dataset, bank, synth, loss, progress):
    import numpy as np
    import torch
    from issue193_lfo_heads import grid97, time1501
    from run_mod_discovery_replication import corr

    curves = dataset["sub_lfo"]
    grid = grid97(curves)
    unique, reverse = torch.unique(grid, return_inverse=True, dim=0)
    _, compressed = bank.encode(unique.numpy())
    sources = {"published_reproduction": dataset["reference"][:, 1],
               "grid_oracle": time1501(grid),
               "code_oracle": time1501(torch.as_tensor(compressed)[reverse]),
               "shuffled_target": curves.roll(len(curves) // 2, dims=0)}
    with torch.no_grad():
        for (kind, seed), run in model_runs.items():
            estimates = run.model.native_curves(dataset["features"], bank)
            sources[f"{kind}:{seed}"] = time1501(torch.from_numpy(estimates))
    _, curve_id = torch.unique(curves, return_inverse=True, dim=0)
    progress.set("Score all DDSP arms on the paper's held-out sounds", len(sources), 5)
    results, per_clip = {}, []
    for i, (name, predicted) in enumerate(sources.items(), 1):
        with torch.no_grad():
            pc = corr(predicted, curves)
            mae = (predicted - curves).abs().mean(1)
            rms = (predicted - curves).square().mean(1).sqrt()
            batch_loss = []
            for offset in range(0, len(curves), 4):
                indices = slice(offset, offset + 4)
                batch_loss.append(audio_loss(synth, loss, dataset, indices, predicted[indices]).item())
        results[name] = {"pcc": float(pc.mean()), "mae": float(mae.mean()), "rmse": float(rms.mean()),
                         "mss": float(np.mean(batch_loss))}
        per_clip.extend({"arm": name, "clip": j, "curve_id": int(group), "pcc": float(p), "mae": float(a)}
                        for j, (group, p, a) in enumerate(zip(curve_id, pc, mae, strict=True)))
        progress.update(i, log=True, message=name)
    return results, per_clip


def fit(args, paper, native, bank, synth, loss, progress):
    import torch
    from obruxo_training.audit import write_json
    from obruxo_training.trainer import atomic_torch_save
    from issue193_lfo_heads import NATIVE, PAPER, make_runs, round_robin, time1501, training_clock

    if min(len(native[k]) for k in ("train", "dev", "test")) == 0:
        raise RuntimeError("Native qualification yielded an empty split")
    t0 = training_clock()
    deadline = t0 + args.seconds
    panel_native = {key: native_arrays(native[key]) for key in ("train", "dev")}
    panel_paper = paper["dev"]
    new_outputs, training_time = {}, {}
    variants = (("ddsp", PAPER, paper["train"], panel_paper), ("native", NATIVE, panel_native["train"], panel_native["dev"]))
    for name, options, train, val in variants:
        states = make_runs(options, bank, train["features"].shape[-1])
        checkpoint = args.output / f"{name}-heads.pt"
        existing = args.output / f"{name}-curves.json"
        if checkpoint.exists() and existing.exists():
            stored = torch.load(checkpoint, weights_only=True, map_location="cpu")
            for (kind, seed), run in states.items():
                run.model.load_state_dict(stored["models"][f"{kind}:{seed}"])
                run.model.eval()
            new_outputs[name] = states
            charge = stored["elapsed"]
            if name == "ddsp" and args.resume_ddsp_charge_seconds is not None:
                charge = args.resume_ddsp_charge_seconds
                if not 0 < charge <= stored["elapsed"]:
                    raise ValueError("Recovery charge exceeds the recorded DDSP duration")
            training_time[name] = charge
            deadline -= charge
            continue
        if name == "ddsp" and args.resume_ddsp_charge_seconds is not None:
            raise ValueError("Recovery charge requires a saved DDSP checkpoint and trace")

        def objectives(model, batch, indices):
            curve = model(batch["features"][indices])
            if name == "ddsp":
                return audio_loss(synth, loss, batch, indices, time1501(curve))
            return (curve - batch["target"][indices]).square().mean()

        @torch.no_grad()
        def evaluate(model, window):
            if name == "native":
                curve = model(val["features"], hard=True)
                return (curve - val["target"]).square().mean().item()
            errors = []
            for offset in range(0, len(val["features"]), 8):
                if training_clock() >= window:
                    return None
                row = slice(offset, offset + 8)
                curve = time1501(model(val["features"][row], hard=True))
                errors.append(audio_loss(synth, loss, val, row, curve).item())
            return sum(errors) / len(errors)

        began = training_clock()
        # Leave a bounded portion of the common training clock for the native heads.
        by = deadline - min(240., args.seconds * .15) if name == "ddsp" else deadline
        trace, durations = round_robin(train, states, objectives, evaluate, progress, args,
                                      phase=f"Train matched {name} readouts", stage=3 if name == "ddsp" else 4,
                                      block_updates=args.block_updates, deadline=by)
        elapsed = training_clock() - began
        write_json(existing, {"trace": trace, "round_seconds": durations, "elapsed": elapsed})
        atomic_torch_save(checkpoint, {"elapsed": elapsed,
                          "models": {f"{kind}:{seed}": state.model.state_dict() for (kind, seed), state in states.items()}})
        new_outputs[name] = states
        training_time[name] = elapsed
    write_json(args.output / "training-timing.json", training_time)
    return new_outputs


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "deps", "ddsp-run", "corpus", "membership", "bank", "native-site", "output"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=10800)
    parser.add_argument("--updates", type=int, default=1280)
    parser.add_argument("--block-updates", type=int, default=80)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--resume-ddsp-charge-seconds", type=int,
                        help="Charge a verified active-time upper bound for an interrupted saved DDSP run")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--phase", choices=("all", "native-prep"), default="all")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 10800 or args.updates < args.block_updates or args.block_updates < 1:
        parser.error("Invalid round size or training budget")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    sys.path[:0] = [str(args.source), str(args.source / "mod_discovery"), str(args.deps)]
    sys.path.append(str(args.native_site))

    import torch
    from obruxo_training.audit import write_json
    from obruxo_training.lfo_bank import LfoBank
    from obruxo_training.surrogate_pilot import Progress
    from issue193_corpus_prepare import read, renderer
    from issue193_lfo_native import collect, provenance, test_native
    from issue193_wide_data import request
    from run_mod_discovery_replication import install_lpc, setup

    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    torch.set_num_threads(6)
    torch.manual_seed(193)
    progress = Progress(args.output)
    progress.stage_count = 5
    try:
        install_lpc()
        bank = LfoBank(read(args.bank))
        _, frozen, synth, loss = setup(SimpleNamespace(source=args.source, device="cpu", channels_last=True))
        path = args.ddsp_run / "best.pt"
        frozen.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
        frozen.requires_grad_(False).eval()
        identities = {"upstream": (args.source / "REVISION").read_text().strip(), "bank_id": bank.bank_id,
                      "feature_checkpoint": provenance(path), "member_manifest": provenance(args.membership),
                      "fitting_sites": hashlib.sha256(args.bank.read_bytes()).hexdigest()}
        manifest = args.output / "sources.json"
        if manifest.exists() and read(manifest) != identities:
            raise ValueError("Preparation cache belongs to a different source version")
        write_json(manifest, identities)
        with renderer(args.output, args.workers, request_for=request) as render:
            plan, native, eligibility = collect(args, read(args.membership)["candidates"], frozen, bank, render, progress)
            if args.phase == "all":
                paper = prep_paper(args, frozen, progress)
                models = fit(args, paper, native, bank, synth, loss, progress)
                native_file = args.output / "native-test.json"
                if native_file.exists():
                    native_cases = read(native_file)
                else:
                    native_cases = test_native(args, native, plan, models["native"], bank, render, progress)
                    write_json(native_file, native_cases)
                scores, cases = paper_metrics(models["ddsp"], paper["test"], bank, synth, loss, progress)
                write_json(args.output / "results.json", {"paper": scores, "ddsp_cases": cases,
                           "native_cases": native_cases, "qualification": eligibility, "sources": identities})
        progress.update(progress.total, state="complete")
    except InterruptedError as e:
        progress.update(progress.done, state="stopped", message=str(e))
        raise
    except Exception as e:
        progress.update(progress.done, state="failed", message=str(e))
        raise


if __name__ == "__main__":
    run()
