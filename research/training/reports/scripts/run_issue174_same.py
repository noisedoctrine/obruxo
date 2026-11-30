"""Run the matched Issue 174 audio-to-patch comparison with frozen SAME encoders."""

# ruff: noqa: E402
import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.io import wavfile
import torch
from torch.nn import functional as F

from run_issue174_scaled import (BATCH, DEV_PER_CATEGORY, EPOCHS, HEADS, LEARNING_RATE, LISTEN_PER_CATEGORY, SEED, add_predictions,
                                 balanced_subset, checkpoint, cohort, fit, inputs_for, predict)
from run_issue174_inverse import freeze, read_json
from issue174_scaled_eval import evaluate, pick_checkpoints, test_summary, write_report
from summarize_issue174_inverse import ENCODER_COLORS, ENCODER_LABELS
from frozen_retrieval.encoders import file_sha256
from obruxo_data.hashing import canonical_sha256
from obruxo_training.audit import write_json
from obruxo_training.codec import PilotCodec, PilotTarget
from obruxo_training.surrogate_codec import SurrogateCodec
from obruxo_training.surrogate_pilot import Progress
from obruxo_training.trainer import atomic_torch_save


MODELS = {"same_s": ("SAME-S", "63a63b7193ee9b6ee9836776c5f3c52a2f9600df"),
          "same_l": ("SAME-L", "54b0fe9c9fc27aa1d5eac36402788efea15f73eb")}
SHAPE = {"temporal": [16, 256], "global": [0, 256]}
SAME_SOURCE = "4007b6f2987bcb760626c2b4ae3e3541753984e9"


def snapshots(hub):
    return {name: hub / f"models--stabilityai--{label}" / "snapshots" / revision
            for name, (label, revision) in MODELS.items()}


def encode_same(out, name, snapshot, examples, paths, progress, stage):
    from check_issue187_pretrained_xpu import load_codec

    progress.set(f"Extract {name.replace('_', '-').upper()} temporal latents", len(paths), stage)
    destination = out / f"{name}-features.pt"
    ids = [row["files"][kind]["sha256"] for row, kind in examples]
    if destination.exists():
        saved = torch.load(destination, map_location="cpu", weights_only=True)
        if saved["input_sha256"] != ids or saved["shape"] != SHAPE:
            raise ValueError(f"Feature cache does not match the frozen inputs: {name}")
        progress.update(len(paths))
        return saved

    model = load_codec("same-codec", snapshot, "xpu")
    if (model.sample_rate, model.downsampling_ratio) != (44_100, 4096):
        raise ValueError(f"Unexpected SAME sample rate or hop: {snapshot}")
    encoded, elapsed = [], []
    for index, path in enumerate(paths, 1):
        start = perf_counter()
        rate, wave = wavfile.read(path)
        if rate != 44_100 or wave.ndim != 2 or wave.shape[1] != 2 or wave.dtype not in (np.float32, np.int16):
            raise ValueError(f"Unexpected input WAV format: {path}")
        audio = torch.as_tensor(wave.T.copy(), device="xpu", dtype=torch.float32).unsqueeze(0)
        if wave.dtype == np.int16:
            audio = audio / 32768
        torch.manual_seed(187)
        with torch.inference_mode():
            raw = model.encode_audio(F.pad(audio, (0, -audio.shape[-1] % model.downsampling_ratio)))
            if raw.shape[:2] != (1, 256) or raw.ndim != 3 or not torch.isfinite(raw).all():
                raise ValueError(f"Invalid temporal latents for {path}: {tuple(raw.shape)}")
            encoded.append(F.adaptive_avg_pool1d(raw.float(), 16)[0].T.cpu())
        elapsed.append(perf_counter() - start)
        progress.update(index)
    del model
    torch.xpu.empty_cache()
    saved = {"values": {"temporal": torch.stack(encoded), "global": torch.empty(len(encoded), 0, 256)},
             "input_sha256": ids, "shape": SHAPE, "encoder_seconds": elapsed}
    atomic_torch_save(destination, saved)
    return saved


def merge_baseline(baseline, name, rows):
    combined = []
    for row in rows:
        prior = read_json(baseline / name / f"{row['case']}.json")
        if any(prior[key] != row[key] for key in ("case", "role", "root", "midi", "category", "input_mp3_kbps")):
            raise ValueError(f"Saved baseline does not correspond to {row['case']}")
        if prior["scores"].keys() & row["scores"].keys():
            raise ValueError(f"Duplicate arm in {row['case']}")
        combined.append({**row, "scores": {**prior["scores"], **row["scores"]}})
    return combined


def run(args):
    sys.path[:0] = [str(path.resolve(strict=True)) for path in (args.same_source, args.prior_scripts)]
    sys.path.append(str(args.native_site.resolve(strict=True)))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    progress = Progress(out)
    progress.stage_count = 17
    started = perf_counter()
    try:
        torch.set_num_threads(4)
        progress.set("Verify the dataset and matched comparison", 1, 1)
        dataset, baseline, binary = (path.resolve(strict=True) for path in (args.dataset, args.baseline, args.lame))
        prior = read_json(baseline / "plan.json")
        manifest = read_json(dataset / "manifest.json")
        if (read_json(baseline / "status.json")["state"] != "complete" or manifest["plan_id"] != prior["dataset"]
                or file_sha256(dataset / "manifest.json") != prior["manifest_sha256"]
                or prior["seed"] != SEED or prior["batch"] != BATCH or prior["epochs"] != list(EPOCHS)
                or prior["learning_rate"] != LEARNING_RATE or prior["device"] != "xpu"
                or prior["torch"] != str(torch.__version__)
                or file_sha256(binary) != read_json(dataset / "plan.json")["plan"]["lame"]["file_sha256"]):
            raise ValueError("Dataset, MP3 decoder, or training contract differs from the baseline")

        source = subprocess.check_output(["git", "-C", str(args.same_source), "rev-parse", "HEAD"], text=True).strip()
        if source != SAME_SOURCE:
            raise ValueError(f"SAME source commit differs from #187: {source}")
        models = snapshots(args.hub.resolve(strict=True))
        rows = manifest["records"]
        codec = PilotCodec()
        native_codec = SurrogateCodec(codec, expanded=False)
        train = [row for row in rows if row["split"] == "train"]
        dev, test = (cohort(rows, split) for split in ("validation", "test"))
        selection_roots = balanced_subset(dev, DEV_PER_CATEGORY, "selection")
        listening = {pair["reference"]["state_id"] for pair in balanced_subset(test, LISTEN_PER_CATEGORY, "listening")}
        if ([pair["reference"]["state_id"] for pair in selection_roots] != prior["selection_roots"]
                or sorted(listening) != prior["test_listening_roots"]):
            raise ValueError("Selection or listening cohort differs from the original run")
        baseline_sources = {name: file_sha256(baseline / name) for name in ("plan.json", "selection.json", "fits.json", "summary.json")}
        baseline_sources.update({name: canonical_sha256([read_json(path) for path in sorted((baseline / name).glob("*.json"))])
                                 for name in ("test-wav", "test-mp3")})
        plan = {"baseline": baseline_sources, "dataset": prior["dataset"], "seed": SEED, "batch": BATCH,
                "epochs": list(EPOCHS), "learning_rate": LEARNING_RATE, "same_source": source,
                "same_patch_sha256": canonical_sha256(subprocess.check_output(["git", "-C", str(args.same_source), "diff"], text=True)),
                "checkpoints": {name: {"revision": path.name, "weights_sha256": file_sha256(path / "model.safetensors"),
                                        "config_sha256": file_sha256(path / "model_config.json")} for name, path in models.items()},
                "feature_shape": SHAPE, "selection_roots": prior["selection_roots"], "test_listening_roots": sorted(listening),
                "sources": {name: file_sha256(Path(__file__).with_name(name)) for name in
                            (Path(__file__).name, "run_issue174_scaled.py", "issue174_scaled_eval.py", "issue174_heads.py")},
                "codec_loader_sha256": file_sha256(args.prior_scripts / "check_issue187_pretrained_xpu.py")}
        freeze(out / "plan.json", plan)
        progress.update(1)

        examples = [(row, "main") for row in train] + [(pair["reference"], "main") for pair in dev]
        train_labels = [PilotTarget.from_dict(row["target"]) for row in train]
        dev_labels = [PilotTarget.from_dict(pair["reference"]["target"]) for pair in dev]
        indices = {pair["reference"]["state_id"]: i + len(train) for i, pair in enumerate(dev)}
        chosen = [indices[pair["reference"]["state_id"]] for pair in selection_roots]
        progress.set("Verify and decode training and development inputs", len(examples), 2)
        paths = inputs_for(dataset, out, examples, binary, progress)
        fits_path = out / "same-fits.json"
        fits = read_json(fits_path) if fits_path.exists() else {}
        candidates = defaultdict(dict)
        stage = 2
        for name, snapshot in models.items():
            stage += 1
            cache = encode_same(out, name, snapshot, examples, paths, progress, stage)
            all_features = cache["values"]
            subset = {key: value[chosen] for key, value in all_features.items()}
            for head in HEADS:
                stage += 1
                arm = f"{name}-{head}"
                updates = EPOCHS[-1] * (len(train) // BATCH)
                progress.set(f"Fit {arm}", updates, stage)
                if arm not in fits:
                    fits[arm] = fit(out, arm, head, SHAPE, all_features, train_labels, dev_labels, codec, "xpu", progress)
                    fits[arm]["median_encode_ms"] = float(np.median(cache["encoder_seconds"][len(train):]) * 1_000)
                    write_json(fits_path, fits)
                progress.update(updates)
                for epoch in EPOCHS:
                    prediction = predict(checkpoint(out, arm, epoch), head, SHAPE, subset, codec, "xpu")
                    add_predictions(candidates, selection_roots, f"{arm}@{epoch}", prediction)
        cases = evaluate(out, dataset, "development-selection", selection_roots, candidates, native_codec, progress, 11, selection=True)
        selected = pick_checkpoints(cases, tuple(fits), EPOCHS)
        for arm, choice in selected.items():
            choice["checkpoint_sha256"] = file_sha256(checkpoint(out, arm, choice["selected_epoch"]))
        freeze(out / "same-selection.json", selected)

        test_examples = [(pair["reference"], kind) for kind in ("main", "stress") for pair in test]
        progress.set("Verify and decode held-out test inputs", len(test_examples), 12)
        test_paths = inputs_for(dataset, out, test_examples, binary, progress)
        test_predictions = {kind: defaultdict(dict) for kind in ("wav", "mp3")}
        for stage, (name, snapshot) in enumerate(models.items(), 13):
            cached = encode_same(out, name + "-test", snapshot, test_examples, test_paths, progress, stage)
            for i, (kind, predictions) in enumerate(test_predictions.items()):
                features = {key: value[i * len(test):(i + 1) * len(test)] for key, value in cached["values"].items()}
                for head in HEADS:
                    arm = f"{name}-{head}"
                    path = checkpoint(out, arm, selected[arm]["selected_epoch"])
                    start = perf_counter()
                    prediction = predict(path, head, SHAPE, features, codec, "xpu")
                    fits[arm][f"test_{kind}_load_and_predict_ms_per_clip"] = 1_000 * (perf_counter() - start) / len(test)
                    add_predictions(predictions, test, arm, prediction)
        write_json(fits_path, fits)
        test_rows = []
        for stage, (kind, predictions) in enumerate(test_predictions.items(), 15):
            name = f"test-{kind}"
            rows = evaluate(out, dataset, name, test, predictions, native_codec, progress, stage, listening=listening)
            test_rows.append(merge_baseline(baseline, name, rows))
        progress.set("Compare SAME and existing encoders on paired tests", 1, 17)
        result = test_summary(*test_rows)
        result["elapsed_seconds"] = perf_counter() - started
        write_json(out / "summary.json", result)
        all_selected = {**read_json(baseline / "selection.json"), **selected}
        write_json(out / "selection.json", all_selected)
        write_json(out / "fits.json", {**read_json(baseline / "fits.json"), **fits})
        write_report(out, result, all_selected,
                     labels={**ENCODER_LABELS, **{name: label for name, (label, _) in MODELS.items()}},
                     colors={**ENCODER_COLORS, "same_s": "#8c3cad", "same_l": "#936432"},
                     followup="The six SAME fits use the pinned #187 codec encoders. Their 256-channel latent sequences "
                              "are pooled into 16 time bins before the trainable readout. Head blocks have the same width and depth as "
                              "in the original comparison. The SAME input projections are smaller because they receive fewer channels. "
                              "The nine existing arms and their baseline scores "
                              "come from the completed 10× run on the same development and test cases.")
        progress.update(1, state="complete")
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "baseline", "output", "lame", "native-site", "same-source", "prior-scripts", "hub"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
