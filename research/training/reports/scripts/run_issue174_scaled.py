"""Fit and select all nine Issue 174 heads on the frozen offline dataset."""

# ruff: noqa: E402
import argparse
from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

from scipy.io import wavfile
import torch
from torch.nn import functional as F

from build_issue174_dataset import lame
from run_issue174_inverse import adapters, feature_rows, freeze, new_head, read_json
from obruxo_data.hashing import canonical_sha256
from obruxo_training.atomic_io import replace_file
from obruxo_training.audit import write_json
from obruxo_training.codec import PilotCodec, PilotTarget
from obruxo_training.model import loss_terms, predicted_targets
from obruxo_training.surrogate_codec import SurrogateCodec
from obruxo_training.surrogate_pilot import Progress
from obruxo_training.trainer import atomic_torch_save
from frozen_retrieval.encoders import file_sha256

from issue174_heads import ENCODERS, HEADS
from issue174_scaled_eval import evaluate, pick_checkpoints, test_summary, write_report


SEED = 174
EPOCHS = (1, 2, 4, 6, 8)
BATCH = 16
LEARNING_RATE = .001
DEV_PER_CATEGORY = 4
LISTEN_PER_CATEGORY = 2


def cohort(rows, split):
    by_root = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            by_root[row["state_id"]].append(row)
    pairs = []
    for root, records in by_root.items():
        ref, = [row for row in records if "stress" in row["files"]]
        other, = [row for row in records if row["id"] != ref["id"]]
        if ref["target"] != other["target"] or ref["midi_id"] == other["midi_id"]:
            raise ValueError(f"Invalid held-out pair for {root}")
        pairs.append({"reference": ref, "transfer": other})
    return pairs


def balanced_subset(pairs, count, purpose):
    categories = defaultdict(list)
    for pair in pairs:
        categories[tuple(pair["reference"]["category"])].append(pair)
    selected = []
    for group in categories.values():
        ordered = sorted(group, key=lambda pair: canonical_sha256((SEED, purpose, pair["reference"]["state_id"])))
        selected.extend(ordered[:count])
    return selected


def inputs_for(dataset, out, examples, binary, progress):
    inputs = []
    decoded = out / "decoded-inputs"
    decoded.mkdir(exist_ok=True)
    for row, kind in examples:
        entry = row["files"][kind]
        path = dataset / entry["file"]
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"Dataset audio does not match the manifest: {path}")
        if entry["format"] != "wav":
            target = decoded / f"{row['id']}-{entry['sha256']}.wav"
            if not target.exists():
                scratch = target.with_suffix(".partial.wav")
                lame(binary, "--silent", "--decode", path, scratch)
                rate, audio = wavfile.read(scratch)
                if rate != 44_100 or audio.shape != (row["frames"], 2):
                    raise ValueError(f"MP3 decoder changed rate or duration: {path}")
                replace_file(scratch, target)
            path = target
        inputs.append(path)
        progress.update(len(inputs))
    return inputs


def encode(out, name, adapter, examples, paths, shapes, progress, stage):
    progress.set(f"Extract {name}", len(paths), stage)
    destination = out / f"{name}-features.pt"
    identities = [row["files"][kind]["sha256"] for row, kind in examples]
    if destination.exists():
        saved = torch.load(destination, map_location="cpu", weights_only=True)
        if saved["input_sha256"] != identities or saved["shape"] != shapes:
            raise ValueError(f"Feature cache contract differs: {name}")
        progress.update(len(paths))
        return saved
    seconds = []
    for index, (_, values, cost) in enumerate(feature_rows(adapter, paths, shapes), 1):
        seconds.append(cost)
        progress.update(index)
    result = {"values": {key: torch.stack(value) for key, value in values.items()}, "input_sha256": identities,
              "shape": shapes, "encoder_seconds": seconds}
    atomic_torch_save(destination, result)
    return result


def checkpoint(out, arm, epoch):
    return out / "checkpoints" / f"{arm}-pass-{epoch:02d}.pt"


def fit(out, arm, head, shapes, values, labels, held_labels, codec, device, progress):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = new_head(head, shapes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    count = len(labels)
    train = {key: value[:count].to(device) for key, value in values.items()}
    held = {key: value[count:].to(device) for key, value in values.items()}
    trace, started = [], perf_counter()
    steps = 0
    for epoch in range(EPOCHS[-1] + 1):
        block = []
        if epoch:
            model.train()
            for picks in torch.randperm(count, generator=rng).split(BATCH):
                got = model(train["temporal"][picks], train["global"][picks])
                loss = loss_terms(got, [labels[i] for i in picks.tolist()], codec)["loss"]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                block.append(float(loss.detach()))
                steps += 1
                progress.update(steps)
        model.eval()
        with torch.no_grad():
            metrics = loss_terms(model(held["temporal"], held["global"]), held_labels, codec)
        trace.append({"epoch": epoch, "steps": steps, "train_loss": sum(block) / len(block) if block else None,
                      **{key: float(value) for key, value in metrics.items()}})
        if epoch in EPOCHS:
            atomic_torch_save(checkpoint(out, arm, epoch), model.state_dict())
    return {"trace": trace, "fit_seconds": perf_counter() - started,
            "parameters": sum(p.numel() for p in model.parameters())}


def predict(path, head, shapes, values, codec, device):
    model = new_head(head, shapes).to(device).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    with torch.no_grad():
        return predicted_targets(model(values["temporal"].to(device), values["global"].to(device)), codec)


def add_predictions(dest, pairs, arm, values):
    for pair, target in zip(pairs, values, strict=True):
        dest[pair["reference"]["state_id"]][arm] = target


def run(args):
    sys.path.append(str(args.native_site.resolve(strict=True)))
    dataset, source, pilot, binary = (path.resolve(strict=True) for path in (args.dataset, args.source, args.pilot, args.lame))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    progress = Progress(out)
    progress.stage_count = 20
    started = perf_counter()
    try:
        torch.set_num_threads(4)
        progress.set("Verify frozen offline dataset", 1, 1)
        manifest = read_json(dataset / "manifest.json")
        plan = read_json(dataset / "plan.json")
        if (read_json(dataset / "status.json")["state"] != "complete" or manifest["plan_id"] != plan["plan_id"]
                or canonical_sha256(plan["plan"]) != plan["plan_id"] or file_sha256(binary) != plan["plan"]["lame"]["file_sha256"]):
            raise ValueError("Unverified dataset or different MP3 backend")
        codec = PilotCodec()
        if codec.to_dict() != plan["plan"]["codec"]:
            raise ValueError("Dataset uses a different basic codec")
        native_codec = SurrogateCodec(codec, expanded=False)
        rows = manifest["records"]
        train_rows = [row for row in rows if row["split"] == "train"]
        dev, test = (cohort(rows, split) for split in ("validation", "test"))
        select_roots = balanced_subset(dev, DEV_PER_CATEGORY, "selection")
        listening = {pair["reference"]["state_id"] for pair in balanced_subset(test, LISTEN_PER_CATEGORY, "listening")}
        if (len(train_rows), len(dev), len(test), len(select_roots), len(listening)) != (1920, 60, 60, 24, 12):
            raise ValueError("Unexpected offline dataset coverage")
        dev_indices = {pair["reference"]["state_id"]: i for i, pair in enumerate(dev)}
        selection_indices = [dev_indices[pair["reference"]["state_id"]] for pair in select_roots]
        expected = read_json(pilot / "plan.json")["encoders"]
        checkpoint_plan = {"dataset": manifest["plan_id"], "manifest_sha256": file_sha256(dataset / "manifest.json"),
                           "encoders": expected, "torch": str(torch.__version__), "device": args.device,
                           "seed": SEED, "batch": BATCH, "learning_rate": LEARNING_RATE, "epochs": list(EPOCHS),
                           "selection": "minimum original-level native MEL-log1p on changed development MIDI",
                           "selection_roots": [pair["reference"]["state_id"] for pair in select_roots],
                           "test_listening_roots": sorted(listening),
                           "sources": {name: file_sha256(Path(__file__).with_name(name)) for name in
                                       (Path(__file__).name, "issue174_scaled_eval.py", "issue174_heads.py")}}
        freeze(out / "plan.json", checkpoint_plan)
        progress.update(1)
        examples = [(row, "main") for row in train_rows] + [(pair["reference"], "main") for pair in dev]
        train_labels = [PilotTarget.from_dict(row["target"]) for row in train_rows]
        dev_labels = [PilotTarget.from_dict(pair["reference"]["target"]) for pair in dev]
        progress.set("Verify and decode training and validation inputs", len(examples), 2)
        paths = inputs_for(dataset, out, examples, binary, progress)
        local = source / "research/modelling/frozen_encoder_retrieval/local_checkpoints"
        fits_path = out / "fits.json"
        fits = read_json(fits_path) if fits_path.exists() else {}
        selection_predictions = defaultdict(dict)
        stage = 2
        for encoder, digest, adapter in adapters(local, args.device):
            info = expected[encoder]
            if digest != info["checkpoint"]:
                raise ValueError(f"Encoder identity differs from the pilot: {encoder}")
            stage += 1
            cached = encode(out, encoder, adapter, examples, paths, info["shape"], progress, stage)
            del adapter
            values = cached["values"]
            subset = {key: value[len(train_rows):][selection_indices] for key, value in values.items()}
            for head in HEADS:
                stage += 1
                arm = f"{encoder}-{head}"
                updates = EPOCHS[-1] * (len(train_rows) // BATCH)
                progress.set(f"Fit {arm}", updates, stage)
                if arm not in fits:
                    fits[arm] = fit(out, arm, head, info["shape"], values, train_labels, dev_labels, codec, args.device, progress)
                    fits[arm]["median_encode_ms"] = float(torch.tensor(cached["encoder_seconds"][len(train_rows):]).median() * 1_000)
                    write_json(fits_path, fits)
                progress.update(updates)
                for epoch in EPOCHS:
                    predicted = predict(checkpoint(out, arm, epoch), head, info["shape"], subset, codec, args.device)
                    add_predictions(selection_predictions, select_roots, f"{arm}@{epoch}", predicted)
        selection_cases = evaluate(out, dataset, "development-selection", select_roots, selection_predictions,
                                   native_codec, progress, 15, selection=True)
        selection = pick_checkpoints(selection_cases, tuple(fits), EPOCHS)
        for arm, info in selection.items():
            info["checkpoint_sha256"] = file_sha256(checkpoint(out, arm, info["selected_epoch"]))
        freeze(out / "selection.json", selection)

        test_examples = [(pair["reference"], kind) for kind in ("main", "stress") for pair in test]
        progress.set("Verify and decode held-out test inputs", len(test_examples), 16)
        test_paths = inputs_for(dataset, out, test_examples, binary, progress)
        test_predictions = {kind: defaultdict(dict) for kind in ("wav", "mp3")}
        for encoder, digest, adapter in adapters(local, args.device):
            info = expected[encoder]
            if digest != info["checkpoint"]:
                raise ValueError(f"Encoder identity changed before test: {encoder}")
            cached = encode(out, encoder + "-test", adapter, test_examples, test_paths, info["shape"], progress, 17)
            del adapter
            for i, (kind, predictions) in enumerate(test_predictions.items()):
                part = {key: value[i * len(test):(i + 1) * len(test)] for key, value in cached["values"].items()}
                for head in HEADS:
                    arm = f"{encoder}-{head}"
                    path = checkpoint(out, arm, selection[arm]["selected_epoch"])
                    tick = perf_counter()
                    predicted = predict(path, head, info["shape"], part, codec, args.device)
                    fits[arm][f"test_{kind}_load_and_predict_ms_per_clip"] = 1_000 * (perf_counter() - tick) / len(test)
                    add_predictions(predictions, test, arm, predicted)
                if encoder == "clap_music":
                    cached_train = torch.load(out / f"{encoder}-features.pt", map_location="cpu", weights_only=True)["values"]
                    ensemble = F.normalize(cached_train["temporal"][:len(train_rows)].mean(1), dim=-1)
                    query = F.normalize(part["temporal"].mean(1), dim=-1)
                    indices = (query @ ensemble.T).argmax(1).tolist()
                    add_predictions(predictions, test, "nearest-clap", [train_labels[index] for index in indices])
                if encoder == ENCODERS[-1]:
                    add_predictions(predictions, test, "template", [codec.default_target()] * len(test))
        write_json(fits_path, fits)
        clean = evaluate(out, dataset, "test-wav", test, test_predictions["wav"], native_codec, progress, 18, listening=listening)
        compressed = evaluate(out, dataset, "test-mp3", test, test_predictions["mp3"], native_codec, progress, 19, listening=listening)
        progress.set("Summarize held-out quality and codec robustness", 1, 20)
        result = test_summary(clean, compressed)
        result["elapsed_seconds"] = perf_counter() - started
        write_json(out / "summary.json", result)
        write_report(out, result, selection)
        progress.update(1, state="complete")
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "output", "source", "pilot", "lame", "native-site"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="xpu")
    run(parser.parse_args())
