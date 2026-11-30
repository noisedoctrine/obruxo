"""Run the matched BEATs, MuQ and EnCodec extension to Issue 174."""

# ruff: noqa: E402
import argparse
from collections import defaultdict
from importlib.metadata import version
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from run_issue174_same import MODELS as SAME_MODELS, merge_baseline
from run_issue174_scaled import (BATCH, DEV_PER_CATEGORY, EPOCHS, HEADS, LEARNING_RATE, LISTEN_PER_CATEGORY, SEED, add_predictions,
                                 balanced_subset, checkpoint, cohort, fit, inputs_for, predict)
from run_issue174_inverse import freeze, read_json
from issue174_retrieval_features import COLORS, LABELS, encode, shape, specs_for
from issue174_scaled_eval import evaluate, pick_checkpoints, test_summary, write_report
from summarize_issue174_inverse import ENCODER_COLORS, ENCODER_LABELS
from frozen_retrieval.encoders import file_sha256
from obruxo_data.hashing import canonical_sha256
from obruxo_training.audit import write_json
from obruxo_training.codec import PilotCodec, PilotTarget
from obruxo_training.surrogate_codec import SurrogateCodec
from obruxo_training.surrogate_pilot import Progress


def prior_hashes(path):
    files = {name: file_sha256(path / name) for name in ("plan.json", "selection.json", "fits.json", "summary.json")}
    for name in ("test-wav", "test-mp3"):
        files[name] = canonical_sha256([read_json(item) for item in sorted((path / name).glob("*.json"))])
    return files


def run(args):
    sys.path.extend(str(path.resolve(strict=True)) for path in (args.native_site, args.deps))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    progress = Progress(out)
    progress.stage_count = 22
    started = perf_counter()
    try:
        torch.set_num_threads(4)
        progress.set("Verify dataset, checkpoints and matched comparison", 1, 1)
        dataset, baseline, previous_same, binary, root = (path.resolve(strict=True) for path in (
            args.dataset, args.baseline, args.previous_same, args.lame, args.checkpoint_root))
        prior = read_json(baseline / "plan.json")
        prior_same = read_json(previous_same / "plan.json")
        manifest = read_json(dataset / "manifest.json")
        if (any(read_json(path / "status.json")["state"] != "complete" for path in (dataset, baseline, previous_same))
                or manifest["plan_id"] != prior["dataset"] or manifest["plan_id"] != prior_same["dataset"]
                or file_sha256(dataset / "manifest.json") != prior["manifest_sha256"]
                or (prior["seed"], prior["batch"], prior["epochs"], prior["learning_rate"]) != (SEED, BATCH, list(EPOCHS), LEARNING_RATE)
                or prior["device"] != "xpu" or prior["torch"] != str(torch.__version__)
                or file_sha256(binary) != read_json(dataset / "plan.json")["plan"]["lame"]["file_sha256"]):
            raise ValueError("Dataset, MP3 decoder, or training contract differs from the baseline")

        models = specs_for(root)
        rows = manifest["records"]
        codec = PilotCodec()
        native_codec = SurrogateCodec(codec, expanded=False)
        train = [row for row in rows if row["split"] == "train"]
        dev, test = (cohort(rows, split) for split in ("validation", "test"))
        selection_roots = balanced_subset(dev, DEV_PER_CATEGORY, "selection")
        listening = {pair["reference"]["state_id"] for pair in balanced_subset(test, LISTEN_PER_CATEGORY, "listening")}
        root_ids = [pair["reference"]["state_id"] for pair in selection_roots]
        if (root_ids != prior["selection_roots"] or root_ids != prior_same["selection_roots"]
                or sorted(listening) != prior["test_listening_roots"]):
            raise ValueError("Selection or listening cohort differs from previous runs")
        plan = {"dataset": prior["dataset"], "baseline": prior_hashes(baseline), "same": prior_hashes(previous_same),
                "seed": SEED, "batch": BATCH, "epochs": list(EPOCHS), "learning_rate": LEARNING_RATE,
                "checkpoints": models, "shapes": {name: shape(name) for name in models}, "selection_roots": root_ids,
                "muq_dependencies": {name: version(name) for name in ("muq", "easydict", "x-clip", "nnAudio", "torch-einops-utils", "beartype", "ftfy")},
                "sources": {name: file_sha256(Path(__file__).with_name(name)) for name in (Path(__file__).name,
                            "issue174_retrieval_features.py", "run_issue174_scaled.py", "issue174_scaled_eval.py", "issue174_heads.py")}}
        freeze(out / "plan.json", plan)
        progress.update(1)

        examples = [(row, "main") for row in train] + [(pair["reference"], "main") for pair in dev]
        train_labels = [PilotTarget.from_dict(row["target"]) for row in train]
        dev_labels = [PilotTarget.from_dict(pair["reference"]["target"]) for pair in dev]
        indices = {pair["reference"]["state_id"]: i + len(train) for i, pair in enumerate(dev)}
        chosen = [indices[state] for state in root_ids]
        progress.set("Verify and decode training and development inputs", len(examples), 2)
        paths = inputs_for(dataset, out, examples, binary, progress)
        fits_path = out / "new-fits.json"
        fits = read_json(fits_path) if fits_path.exists() else {}
        candidates = defaultdict(dict)
        stage = 2
        for name, spec in models.items():
            stage += 1
            cache = encode(out, root, name, spec, examples, paths, progress, stage)
            features = cache["values"]
            subset = {key: value[chosen] for key, value in features.items()}
            for head in HEADS:
                stage += 1
                arm = f"{name}-{head}"
                updates = EPOCHS[-1] * (len(train) // BATCH)
                progress.set(f"Fit {LABELS[name]} + {head}", updates, stage)
                if arm not in fits:
                    fits[arm] = fit(out, arm, head, shape(name), features, train_labels, dev_labels, codec, "xpu", progress)
                    fits[arm]["median_encode_ms"] = float(np.median(cache["encoder_seconds"][len(train):]) * 1_000)
                    write_json(fits_path, fits)
                progress.update(updates)
                for epoch in EPOCHS:
                    prediction = predict(checkpoint(out, arm, epoch), head, shape(name), subset, codec, "xpu")
                    add_predictions(candidates, selection_roots, f"{arm}@{epoch}", prediction)
        cases = evaluate(out, dataset, "development-selection", selection_roots, candidates, native_codec, progress, 15, selection=True)
        selected = pick_checkpoints(cases, tuple(fits), EPOCHS)
        for arm, choice in selected.items():
            choice["checkpoint_sha256"] = file_sha256(checkpoint(out, arm, choice["selected_epoch"]))
        freeze(out / "new-selection.json", selected)

        test_examples = [(pair["reference"], kind) for kind in ("main", "stress") for pair in test]
        progress.set("Verify and decode held-out test inputs", len(test_examples), 16)
        test_paths = inputs_for(dataset, out, test_examples, binary, progress)
        predictions = {kind: defaultdict(dict) for kind in ("wav", "mp3")}
        for stage, (name, spec) in enumerate(models.items(), 17):
            cache = encode(out, root, name, spec, test_examples, test_paths, progress, stage, test=True)
            for i, (kind, by_root) in enumerate(predictions.items()):
                features = {key: value[i * len(test):(i + 1) * len(test)] for key, value in cache["values"].items()}
                for head in HEADS:
                    arm = f"{name}-{head}"
                    path = checkpoint(out, arm, selected[arm]["selected_epoch"])
                    start = perf_counter()
                    prediction = predict(path, head, shape(name), features, codec, "xpu")
                    fits[arm][f"test_{kind}_load_and_predict_ms_per_clip"] = 1_000 * (perf_counter() - start) / len(test)
                    add_predictions(by_root, test, arm, prediction)
        write_json(fits_path, fits)
        test_rows = []
        for stage, (kind, by_root) in enumerate(predictions.items(), 20):
            name = f"test-{kind}"
            rows = evaluate(out, dataset, name, test, by_root, native_codec, progress, stage, listening=listening)
            test_rows.append(merge_baseline(previous_same, name, merge_baseline(baseline, name, rows)))
        progress.set("Compare all encoders on paired tests", 1, 22)
        result = test_summary(*test_rows)
        result["elapsed_seconds"] = perf_counter() - started
        write_json(out / "summary.json", result)
        all_selected = {**read_json(previous_same / "selection.json"), **selected}
        write_json(out / "selection.json", all_selected)
        write_json(out / "fits.json", {**read_json(previous_same / "fits.json"), **fits})
        write_report(out, result, all_selected,
                     labels={**ENCODER_LABELS, **{name: label for name, (label, _) in SAME_MODELS.items()}, **LABELS},
                     colors={**ENCODER_COLORS, "same_s": "#8c3cad", "same_l": "#936432", **COLORS},
                     followup="The new arms use BEATs contextual patch features averaged over frequency, standalone MuQ's last "
                              "hidden states, and EnCodec's continuous encoder output before quantization. These frozen mono "
                              "sequences are pooled into 16 time bins. Input projection sizes vary with encoder width. Earlier "
                              "CIR, CLAP, JEPA V7 and SAME render scores are reused on the same cases.")
        progress.update(1, state="complete")
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "baseline", "previous-same", "output", "lame", "native-site", "checkpoint-root", "deps"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
