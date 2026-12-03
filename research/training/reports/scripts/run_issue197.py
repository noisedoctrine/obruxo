"""Run a resumable, matched native LFO recovery comparison."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.workspace = args.workspace.resolve()
    args.output = args.output.resolve()
    args.corpus = args.workspace / "datasets/presetshare/raw/presetshare_files"
    args.prior = args.workspace / "tmp/issue195-routing"
    args.bank = args.workspace / "research/training/outputs/lfo-bank-periodic-boundary-20261016/bank.json"
    args.native = Path(sys.prefix).parent / "obruxo-data-generation/Lib/site-packages"
    if not args.native.exists():
        args.native = Path.home() / "miniforge3/envs/obruxo-data-generation/Lib/site-packages"
    return args


def selection(args, manifest, old, excluded):
    valid = {r["id"] for r in old["test_rows"]}
    limits = (6, 3, 1) if args.smoke else (192, 48, 48)
    result = {}
    for fold, limit in zip(("train", "dev", "test"), limits, strict=True):
        candidates = sorted(manifest["groups"][fold], key=lambda r: sha256(("197/" + r["id"]).encode()).digest())
        if fold == "test":
            candidates = [r for r in candidates if r["id"] in valid and canonical_sha256(r["swap"]) not in excluded]
        result[fold] = candidates[:limit]
        if len(result[fold]) < limit:
            raise ValueError(f"Insufficient {fold} cases ({len(result[fold])}/{limit})")
    return result


def fit_data(args, groups, depths, render, progress):
    pools = {domain: {"train": [], "dev": []} for domain in ("simple", "corpus")}
    temporal = defaultdict(list)
    total = sum(len(v) for k, v in groups.items() if k != "test")
    progress.set("Prepare matched training and validation audio", total, 2)
    done = 0
    for fold in ("train", "dev"):
        for row in groups[fold]:
            check_stop(args)
            key = row["id"]
            simple_file = args.output / "cache" / f"{key}.pt"
            if not simple_file.exists():
                r, doc = host(args, row, "simple")
                states = [state(row["anchor"], label, row["rate"], row["strength"]) for label in LABELS]
                waves = draw(render, r, doc, depths, states, 0, "training")
                data = {}
                for label, wave in zip(LABELS, waves, strict=True):
                    spec = spectrum(wave)
                    if spec is not None:
                        data[label] = {"mel": descriptor(spec), "spectrum": [spec[0]]}
                save_features(simple_file, data)
            for domain, clips in (("simple", load_features(simple_file)),
                                  ("corpus", load_features(args.prior / "bank" / f"{key}-core.pt"))):
                for label in LABELS:
                    if label not in clips:
                        continue
                    target = state(row["anchor"], label, row["rate"], row["strength"])
                    pools[domain][fold].append((clips[label]["mel"], target))
                    if fold == "train" and label == "cutoff":
                        temporal[domain].append((row, clips[label]["spectrum"][0]))
            done += 1
            progress.update(done, log=done % 32 == 0)
    return pools, temporal


def check_stop(args):
    if (args.output / "stop.request").exists():
        raise InterruptedError("Stop requested")


def evaluate(args, src, domain, assigned, depths, render, models, cb, count):
    row, doc = host(args, src, domain)
    temporal, proposer, avg = models
    rng = np.random.default_rng(int(src["id"][:8], 16))
    truth = state(row["swap"], assigned, row["rate"], row["strength"])
    cutoff = {**truth, "label": "cutoff"}
    outputs, logs, temporal_metrics = {}, {}, {}
    for task, target in (("known", cutoff), ("joint", truth)):
        check_stop(args)
        prefix = domain + "/" + task
        ref_a = spectrum(draw(render, row, doc, depths, [target], 0, prefix + "/target")[0])
        named = {"target": target, "repeat": target, "off": {**target, "label": "off"},
                 "mean_supplied": {**target, "curve": avg.tolist()}}
        if task == "joint":
            named["mean_blind"] = state(avg, "cutoff", .25, 1.)
        oracle_names = {}
        if ref_a is not None:
            feature = descriptor(ref_a)
            if task == "known":
                curve, trace, phase = temporal.predict(row, ref_a[0])
                named["temporal"] = {**target, "curve": curve.tolist()}
                expected = np.interp(phase, GRID, target["curve"])
                temporal_metrics = {"trace_mae": float(np.mean(abs(expected - trace))),
                                    "mean_trace_mae": float(np.mean(abs(expected - np.interp(phase, GRID, avg)))),
                                    "trace_correlation": float(np.corrcoef(expected, trace)[0, 1])
                                    if min(expected.std(), trace.std()) > 1e-7 else None}
                seeds = proposer.retrieve(feature, count, label="cutoff")
                candidates = {k: [{**target, "curve": project(s["curve"])} for s in seeds]
                              for k, project in (("grid", list), ("spline", lambda c: spline(c).tolist()), ("code", cb.project))}
            else:
                candidates = {"retrieve": proposer.retrieve(feature, count), "flow": proposer.flow(feature, count, rng)}
            for kind, starts in candidates.items():
                selected, log = search(render, row, doc, depths, ref_a, starts,
                                       lambda s, i: edit(s, rng, kind, cb, task == "joint", i),
                                       prefix + "/" + kind)
                logs[prefix + "/" + kind] = log
                named.update({kind + "_" + k: s for k, s in selected.items()})
                if task == "joint":
                    oracle_names[kind] = []
                    for i, s in enumerate(starts):
                        key = f"{kind}_proposal_{i}"
                        named[key] = s
                        oracle_names[kind].append(key)
        # Group identical parameter choices so first, ranked and revised share the same transfer render.
        # The independent source repeat retains its own render request.
        unique, indices, keys = [], {}, []
        for label, s in named.items():
            fingerprint = (canonical_sha256(s), label if label in ("target", "repeat") else "prediction")
            if fingerprint not in indices:
                indices[fingerprint] = len(unique)
                unique.append(s)
            keys.append(indices[fingerprint])
        specs = [spectrum(w) for w in draw(render, row, doc, depths, unique, 2, prefix + "/transfer")]
        ref_b = specs[0]
        measures = {}
        for (label, s), idx in zip(named.items(), keys, strict=True):
            measures[label] = {"error": score(ref_b, specs[idx]),
                               "mae": float(np.mean(abs(np.array(s["curve"]) - target["curve"]))),
                               "route": bool(s["label"] == target["label"]), "prediction": s}
        for kind, names in oracle_names.items():
            ok = [measures[k] for k in names if measures[k]["error"] is not None]
            if ok:
                measures[kind + "_oracle"] = min(ok, key=lambda v: v["error"])
        outputs[task] = measures
    return {"id": row["id"], "domain": domain, "assigned": assigned, "outputs": outputs,
            "clock_prediction": temporal_metrics, "input_losses": logs}


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cache").mkdir(exist_ok=True)
    (args.output / "cases").mkdir(exist_ok=True)
    progress = Progress(args.output)
    progress.stage_count = 5
    began = training_clock()
    started_at = datetime.now(timezone.utc).isoformat()
    try:
        torch.set_num_threads(3)
        depths = read(args.prior / "calibration.json")["depths"]
        bank = LfoBank(read(args.bank))
        excluded = {r["curve_sha256"] for r in bank.to_dict()["bank"]["fitted_rows"]}
        groups = selection(args, read(args.prior / "manifest.json"), read(args.prior / "results.json"), excluded)
        lock = {"smoke": args.smoke, "bank": bank.bank_id, "depths": depths, "seed": 197,
                "members": {k: [r["id"] for r in v] for k, v in groups.items()}}
        path = args.output / "protocol.json"
        if path.exists() and read(path) != lock:
            raise ValueError("Output belongs to a different experiment")
        write_json(path, lock)
        with renderer(args.output, 4, request_for=request) as native_render:
            def render(jobs):
                waves = native_render(jobs)
                progress.failures += sum(w is None for w in waves)
                return waves
            progress.set("Check LFO clock against native amplitude modulation", 1, 1)
            ck = args.output / "clock.json"
            if not ck.exists():
                write_json(ck, clock_check(args, groups["train"][0], depths, render))
            clock = read(ck)
            progress.update(1)
            pools, temporal = fit_data(args, groups, depths, render, progress)
            progress.set("Fit temporal, retrieval and flow models", 2, 3)
            models, fits = {}, {}
            for idx, domain in enumerate(("simple", "corpus"), 1):
                data = pools[domain]
                proposer = Proposer(data["train"], data["dev"], args.smoke)
                avg = np.mean([r["anchor"] for r, _ in temporal[domain]], axis=0)
                models[domain] = (Temporal(temporal["simple"], clock), proposer, avg)
                fits[domain] = {"training_examples": len(data["train"]), "validation_examples": len(data["dev"]),
                                "temporal_training": len(temporal["simple"]), "flow_curve": proposer.history}
                progress.update(idx)
            write_json(args.output / "fits.json", fits)
            cb = Codebook(bank)
            total = len(groups["test"]) * 2
            progress.set("Compare recovery on new MIDI across matched backgrounds", total, 4)
            count = 2 if args.smoke else 8
            done = 0
            for index, row in enumerate(groups["test"]):
                for domain in models:
                    check_stop(args)
                    path = args.output / "cases" / f"{row['id']}-{domain}.json"
                    if not path.exists():
                        result = evaluate(args, row, domain, LABELS[index % 3], depths, render, models[domain], cb, count)
                        write_json(path, result)
                    done += 1
                    progress.update(done, log=True)
        progress.set("Score matched predictions and export findings", 1, 5)
        from issue197_report import export
        export(args.output)
        progress.update(1, state="complete")
    except Exception as error:
        progress.update(progress.done, state="stopped" if isinstance(error, InterruptedError) else "failed", message=str(error))
        raise
    finally:
        with (args.output / "session-timing.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"started_at": started_at, "ended_at": datetime.now(timezone.utc).isoformat(),
                                     "awake_seconds": training_clock() - began}) + "\n")


if __name__ == "__main__":
    args = arguments()
    research = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(research / p) for p in ("training", "data_generation", "modelling/frozen_encoder_retrieval")]
    sys.path.append(str(args.native))
    import torch
    from issue193_lfo_heads import training_clock
    from issue193_corpus_prepare import read, load_features, save_features, renderer
    from issue193_wide_data import request
    from issue197_models import GRID, LABELS, Proposer, Temporal, state
    from issue197_native import Codebook, clock_check, descriptor, draw, edit, host, score, search, spectrum, spline
    from obruxo_data.hashing import canonical_sha256
    from obruxo_training.audit import write_json
    from obruxo_training.lfo_bank import LfoBank
    from obruxo_training.surrogate_pilot import Progress
    main(args)
