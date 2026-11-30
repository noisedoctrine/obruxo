"""Run the bounded nine-arm basic Vital reconstruction pilot for issue 174."""

# ruff: noqa: E402
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.io import wavfile
import torch

RESEARCH = Path(__file__).resolve().parents[3]
FROZEN = RESEARCH / "modelling" / "frozen_encoder_retrieval"
sys.path[:0] = [str(RESEARCH / "data_generation"), str(RESEARCH / "training"), str(FROZEN)]

from frozen_retrieval.encoders import (file_sha256, load_adapter, load_checkpoint_lock, resolve_checkpoint,
                                       resolve_source_checkout)
from obruxo_data.hashing import canonical_sha256
from obruxo_data.midi import Performance
from obruxo_data.render.base import RenderRequest
from obruxo_data.render.qa import audio_float32_sha256
from obruxo_training.audit import write_json
from obruxo_training.codec import PilotCodec, PilotTarget
from obruxo_training.evaluate import audio_distances
from obruxo_training.model import loss_terms, predicted_targets
from obruxo_training.render_profile import BASIC_PREROLL_FRAMES
from obruxo_training.reproducibility import fixed_generator_phases
from obruxo_training.surrogate_codec import SurrogateCodec
from obruxo_training.surrogate_pilot import Progress, native_session
from obruxo_training.surrogate_pilot_data import make_cohorts
from obruxo_training.trainer import atomic_torch_save

from issue174_heads import ENCODERS, HEADS, InverseHead, read_tokens, reduce_grid


SEED = 174
TRAIN_ROOTS = 96
DEV_ROOTS = 24
STEPS = 200
CHECKPOINT_INTERVAL = 25
BATCH = 8
LR = .001
SECONDS = 3600


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"frozen run identity changed: {path}")
    else:
        write_json(path, value)


def plan_for(source, pilot, codec):
    outputs = source / "research" / "training" / "outputs"
    reservation = outputs / "basic-confirmation-reserved-20261026" / "reservation.json"
    cohort = make_cohorts(reservation.with_name("pool.json"), reservation, codec,
                          SurrogateCodec(codec.basic, expanded=True))
    original = read_json(pilot / "plan.json")
    basic = cohort["stages"]["basic"]
    if (canonical_sha256(original["plan"]) != original["id"]
            or canonical_sha256(basic) != canonical_sha256(original["plan"]["stages"]["basic"])):
        raise ValueError("#172 basic labels or render recipes differ from the audited authored pool")
    seen = [row for index, row in enumerate(basic["pairs"][:4 * TRAIN_ROOTS])
            if index % 2 == (index // 4) % 2]
    groups = defaultdict(list)
    for row in basic["cases"]:
        if row["midi_role"] == "new":
            groups[row["state_id"]].append(row)
    dev = list(groups.values())[:DEV_ROOTS]
    # Swap the two held-out styles across roots to balance which MIDI serves as input.
    dev = [rows if index % 2 == 0 else rows[::-1] for index, rows in enumerate(dev)]
    roots = {row["state_id"] for row in seen}
    dev_roots = {pair[0]["state_id"] for pair in dev}
    seen_midi = {row["midi_id"] for row in seen}
    dev_midi = {row["midi_id"] for pair in dev for row in pair}
    reserved = read_json(reservation)
    if (len(roots) != TRAIN_ROOTS or len(seen) != 2 * TRAIN_ROOTS or len(dev_roots) != DEV_ROOTS
            or roots & dev_roots or seen_midi & dev_midi
            or (roots | dev_roots) & {row["lineage_id"] for row in reserved["cases"]}
            or (seen_midi | dev_midi) & {canonical_sha256(row["performance"]) for row in reserved["performances"]}
            or any(len(pair) != 2 or pair[0]["target"] != pair[1]["target"] for pair in dev)):
        raise ValueError("pilot splits or transfer pairs are invalid")
    return {"codec": codec.basic.to_dict(), "source_plan": original["id"], "pool": cohort["pool_id"],
            "reservation": cohort["reservation_id"], "train": seen, "dev": dev,
            "train_midi": len(seen_midi), "dev_midi": len(dev_midi)}


def audio_identity(codec, target, performance):
    return RenderRequest(preset_json=fixed_generator_phases(codec.decode(target)).decode(),
                         performance=performance, renderer_id=codec.basic.contract.renderer_id,
                         tail_seconds=codec.basic.contract.tail_seconds, preroll_frames=BASIC_PREROLL_FRAMES).request_id


def job(row, label):
    return label, PilotTarget.from_dict(row["target"]), Performance.from_dict(row["performance"])


def source_audio(out, pilot, plan, codec):
    ledger = [json.loads(line) for line in (pilot / "renders.jsonl").read_text(encoding="utf-8").splitlines()]
    receipts = {row["label"]: row for row in ledger if row["event"] == "outcome"}
    audio_dir = out / "audio"
    audio_dir.mkdir(exist_ok=True)
    source_paths, reuse = {}, {}
    for pair in plan["dev"]:
        for row in pair:
            case = row["case_id"]
            label, target, performance = job(row, case + ":source")
            receipt = receipts[label]
            source = np.load(pilot / "cases" / "basic-source" / f"{case}.npy", allow_pickle=False)
            if (receipt["status"] != "accepted" or receipt["request_id"] != audio_identity(codec, target, performance)
                    or receipt["qa"]["audio_float32_sha256"] != audio_float32_sha256(source)):
                raise ValueError(f"cached source failed receipt check: {case}")
            destination = audio_dir / f"eval-{case}.wav"
            wavfile.write(destination, 44_100, source)
            source_paths[case] = destination
            reuse[receipt["request_id"]] = (destination, receipt)

    return source_paths, receipts, reuse


def training_audio(out, plan, codec, receipts, reuse, tick):
    audio_dir = out / "audio"
    sources = {}
    progress, guard = tick
    progress.set("Collect basic-codec training audio", len(plan["train"]), 2)
    pending = [job(row, row["pair_id"] + ":original") for row in plan["train"]]
    with native_session(out, codec, workers=1) as render:
        for start in range(0, len(pending), 4):
            guard()
            jobs = pending[start:start + 4]
            missing = []
            for label, target, performance in jobs:
                request = audio_identity(codec, target, performance)
                path = audio_dir / (label.split(":")[0] + ".wav")
                if request in reuse:
                    sources[label] = {"path": str(reuse[request][0]), "receipt": reuse[request][1]}
                else:
                    sources[label] = {"path": str(path), "request_id": request}
                    missing.append((label, target, performance))
                prior = receipts.get(label)
                if prior is not None and prior["request_id"] != request:
                    raise ValueError(f"#172 training receipt differs from the audited recipe: {label}")
            for (label, _, _), (audio, receipt) in zip(missing, render(missing) if missing else (), strict=True):
                if audio is None or receipt["provenance"]["request_id"] != sources[label]["request_id"]:
                    progress.failures += 1
                    raise RuntimeError(f"source render failed for {label}: {receipt['status']}")
                path = Path(sources[label]["path"])
                wavfile.write(path, 44_100, audio)
                sources[label]["receipt"] = receipt
            progress.update(start + len(jobs))
    write_json(out / "training-audio.json", sources)
    return [Path(sources[row["pair_id"] + ":original"]["path"]) for row in plan["train"]]


def adapters(root, device):
    lock = load_checkpoint_lock(root / "checkpoint-lock.json")
    lock["models"].update(load_checkpoint_lock(FROZEN / "issue167-checkpoint-lock.json")["models"])
    for name in ENCODERS:
        checkpoint, entry, digest = resolve_checkpoint(name, root, lock)
        yield name, digest, load_adapter(name, checkpoint, entry, digest, checkpoint_root=root, device=device,
                                          source_root=resolve_source_checkout(root, entry))


def feature_rows(adapter, paths, identity):
    features = defaultdict(list)
    for path in paths:
        start = perf_counter()
        grid, global_tokens = read_tokens(adapter, path)
        if not (torch.isfinite(grid).all() and torch.isfinite(global_tokens).all()):
            raise ValueError(f"nonfinite {adapter.name} features: {path}")
        if adapter.device == "xpu":
            torch.xpu.synchronize()
        feature = reduce_grid(grid, global_tokens)
        shape = {"grid": list(grid.shape), "global": list(global_tokens.shape),
                 "temporal": list(feature["temporal"].shape)}
        if identity is not None and shape != identity:
            raise ValueError(f"unexpected source token shape: {shape} versus {identity}")
        identity = shape
        for key, value in feature.items():
            features[key].append(value)
        yield identity, features, perf_counter() - start


def new_head(name, shapes):
    return InverseHead(name, shapes["temporal"][-1], shapes["global"][-1], shapes["global"][0])


def fit_head(name, shapes, features, train, dev, codec, device, progress, guard, checkpoint_dir):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = new_head(name, shapes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    values = {key: value.to(device) for key, value in features.items()}
    held = {key: value[len(train):] for key, value in values.items()}
    order = torch.cat([torch.randperm(len(train), generator=rng) for _ in range(1 + STEPS * BATCH // len(train))])
    started = perf_counter()
    curve, interval_losses = [], []
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for update in range(STEPS + 1):
        guard()
        if update:
            picks = order[(update - 1) * BATCH:update * BATCH]
            model.train()
            result = model(values["temporal"][picks], values["global"][picks])
            loss = loss_terms(result, [train[i] for i in picks.tolist()], codec)["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            interval_losses.append(float(loss.detach()))
        if update % CHECKPOINT_INTERVAL == 0 or update == STEPS:
            model.eval()
            with torch.no_grad():
                stats = loss_terms(model(held["temporal"], held["global"]), dev, codec)
            curve.append({"update": update, "train_loss": float(np.mean(interval_losses)) if update else None,
                          **{key: float(value) for key, value in stats.items()}})
            interval_losses.clear()
            if 0 < update < STEPS:
                atomic_torch_save(checkpoint_dir / f"step-{update:04d}.pt", model.state_dict())
        progress.update(update)
    with torch.no_grad():
        start = perf_counter()
        patches = predicted_targets(model(held["temporal"], held["global"]), codec)
        head_seconds = perf_counter() - start
    return model, patches, curve, head_seconds / len(dev), perf_counter() - started


def measure(reference, candidates):
    norm = lambda audio: float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    ref_rms = norm(reference)
    gains = [ref_rms / max(norm(audio), 1e-8) for audio in candidates]
    raw = audio_distances(np.stack([reference] * len(candidates)), np.stack(candidates))
    matched = audio_distances(np.stack([reference] * len(candidates)),
                              np.stack([audio * gain for audio, gain in zip(candidates, gains, strict=True)]))
    frame = 1024
    def envelope(audio):
        windows = audio[:len(audio) // frame * frame].reshape(-1, frame, 2)
        return np.sqrt(np.mean(windows**2, axis=1))
    def side_fraction(audio):
        return norm(audio[:, 0] - audio[:, 1]) / max(2 * norm(audio), 1e-8)
    return [{"mrstft": a["mrstft"], "gain_matched_mrstft": b["mrstft"], "rms_relative": a["rms_relative"],
             "gain_db": 20 * np.log10(gain), "side_fraction_error": abs(side_fraction(reference) - side_fraction(audio)),
             "envelope_mae": float(np.abs(envelope(reference) - envelope(audio)).mean())}
            for a, b, gain, audio in zip(raw, matched, gains, candidates, strict=True)]


def evaluate(out, plan, codec, patches, paths, progress, guard):
    progress.set("Render predicted patches in Vital", 2 * len(plan["dev"]), 15)
    result = []
    with native_session(out, codec, workers=1) as render:
        for index, pair in enumerate(plan["dev"]):
            guard()
            for role, row in zip(("reference", "transfer"), pair, strict=True):
                case = row["case_id"]
                performance = Performance.from_dict(row["performance"])
                _, reference = wavfile.read(paths[case])
                targets = {"template": codec.basic.default_target(), **{arm: values[index] for arm, values in patches.items()}}
                jobs = [(f"{case}:{arm}", target, performance) for arm, target in targets.items()]
                outcomes = render(jobs)
                scores = {arm: {"target": target.to_dict(), "status": receipt["status"]}
                          for (arm, target), (_, receipt) in zip(targets.items(), outcomes, strict=True)}
                accepted = [(arm, audio) for arm, (audio, _) in zip(targets, outcomes, strict=True) if audio is not None]
                progress.failures += len(targets) - len(accepted)
                if accepted:
                    values = measure(reference, [audio for _, audio in accepted])
                    for (arm, audio), score in zip(accepted, values, strict=True):
                        scores[arm].update(score)
                        wavfile.write(out / "audio" / f"{case}-{arm}.wav", 44_100, audio)
                result.append({"case": case, "root": row["state_id"], "midi": row["midi_id"], "role": role,
                               "category": row["target"]["categorical"], "scores": scores})
                write_json(out / "cases.json", result)
                progress.update(len(result))
    return result


def run(args):
    if args.native_site is not None:
        sys.path.append(str(args.native_site.resolve(strict=True)))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    progress = Progress(out)
    progress.stage_count = 16
    start = perf_counter()

    def guard():
        if perf_counter() - start > SECONDS:
            raise TimeoutError("the bounded pilot reached 60 minutes")

    try:
        torch.set_num_threads(4)
        source = args.source.resolve()
        pilot = source / "research/training/outputs/issue172-surrogate-pilot-20261126"
        codec = SurrogateCodec(PilotCodec(), expanded=False)
        progress.set("Audit cohorts and qualify frozen encoder taps", 4, 1)
        plan = plan_for(source, pilot, codec)
        paths, receipts, reuse = source_audio(out, pilot, plan, codec)
        probe = paths[plan["dev"][0][0]["case_id"]]
        root = source / "research/modelling/frozen_encoder_retrieval/local_checkpoints"
        progress.update(1)
        metadata = {}
        for name, digest, adapter in adapters(root, args.device):
            shape, _, cost = next(feature_rows(adapter, [probe], None))
            counts = {head: sum(p.numel() for p in new_head(head, shape).parameters()) for head in HEADS}
            metadata[name] = {"checkpoint": digest, "shape": shape, "parameters": counts}
            del adapter
            progress.update(1 + len(metadata), log=True, message=f"{name} {shape} ({cost:.2f} s)")
        freeze(out / "plan.json", {**plan, "encoders": metadata, "seed": SEED, "steps": STEPS, "batch": BATCH,
                                  "checkpoint_interval": CHECKPOINT_INTERVAL,
                                  "learning_rate": LR, "limit_seconds": SECONDS, "device": args.device,
                                  "runner_sha256": file_sha256(Path(__file__)),
                                  "heads_sha256": file_sha256(Path(__file__).with_name("issue174_heads.py"))})
        if args.audit_only:
            progress.update(4, state="complete")
            return
        train_paths = training_audio(out, plan, codec, receipts, reuse, (progress, guard))
        train = [PilotTarget.from_dict(row["target"]) for row in plan["train"]]
        dev = [PilotTarget.from_dict(pair[0]["target"]) for pair in plan["dev"]]
        inputs = train_paths + [paths[pair[0]["case_id"]] for pair in plan["dev"]]
        stage, patches, fits = 2, {}, {}
        for encoder, _, adapter in adapters(root, args.device):
            shape = metadata[encoder]["shape"]
            stage += 1
            progress.set(f"Cache {encoder} audio features", len(inputs), stage)
            seconds = []
            for i, (_, rows, cost) in enumerate(feature_rows(adapter, inputs, shape), 1):
                guard()
                seconds.append(cost)
                progress.update(i)
            cache = {key: torch.stack(value) for key, value in rows.items()}
            atomic_torch_save(out / f"{encoder}-features.pt", {"features": cache, "seconds": seconds,
                              "input_sha256": [file_sha256(path) for path in inputs]})
            del adapter
            for head in HEADS:
                stage += 1
                arm = f"{encoder}-{head}"
                progress.set(f"Train {arm}", STEPS, stage)
                model, patches[arm], curve, head_seconds, train_seconds = fit_head(
                    head, shape, cache, train, dev, codec.basic, args.device, progress, guard,
                    checkpoint_dir=out / "checkpoints" / arm)
                atomic_torch_save(out / f"{arm}.pt", model.state_dict())
                fits[arm] = {"curve": curve, "parameters": metadata[encoder]["parameters"][head],
                             "fit_seconds": train_seconds, "head_seconds_per_clip": head_seconds,
                             "median_encode_seconds": float(np.median(seconds[len(train):]))}
                write_json(out / "fits.json", fits)
        cases = evaluate(out, plan, codec, patches, paths, progress, guard)
        progress.set("Summarize matched native results", 1, 16)
        from summarize_issue174_inverse import summarize
        summarize(out, fits, cases, plan)
        progress.update(1, state="complete")
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Primary checkout containing pinned local assets")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="xpu")
    parser.add_argument("--native-site", type=Path, help="Use the pinned native renderer packages after the encoder environment")
    parser.add_argument("--audit-only", action="store_true")
    run(parser.parse_args())
