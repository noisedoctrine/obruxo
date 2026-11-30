"""Qualify the selected Issue 187 checkpoint and audit the frozen Issue 173 baseline."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import torch

import issue187_surrogate_adapters as adapters
import run_issue187_surrogates as experiment
import run_surrogate_model_selection as inversion
from obruxo_training.issue187_stage2 import MidiEmbeddingCache, load_midi_encoder
from obruxo_training.spectral import FFT_SIZES, SpectralTargets, spectral_spec


BASE = experiment.baseline
DEVICE = experiment.DEVICE
ARM = "latent-residual_mlp"
LABEL = "Residual MLP + SAME-S"
UPDATE = 6_000
REPORT = BASE.TRAINING / "reports/issue187_pretrained_vital_surrogates"
BASELINE = experiment.PROXY_SOURCE
PREVIEWS = BASELINE.parent / "issue173-listening-test-20261127"
ROLES = ("source", "start", "residual_mlp")
FEATURES = (*map(str, FFT_SIZES), "lr_envelope", "side_envelope")


def verify_checkpoint(formal, qualification, midi_path, controls):
    selected = experiment.read_json(REPORT / "STAGE2_SMALL_SELECTION.json")
    snapshot = experiment.CHECKPOINTS["same-s"]
    decision = experiment.read_json(formal / "decisions.json")
    qualified = experiment.read_json(qualification)
    path = formal / f"adapter-{ARM}-{UPDATE}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    report = saved["report"]
    arm_report = experiment.read_json(formal / f"arm-{ARM}.json")
    arm_report.pop("elapsed_seconds", None)  # The arm writes total elapsed time after saving the milestone.
    validation = experiment.read_json(formal / f"validation-{ARM}-{UPDATE}.json")
    metrics = validation["metrics"]
    with (REPORT / "STAGE2_TRAINING_TIME.csv").open(encoding="utf-8", newline="") as stream:
        published, = (row for row in csv.DictReader(stream) if row["arm"] == LABEL and int(row["updates"]) == UPDATE)
    if (ARM not in decision["completed_configurations"] or ARM not in qualified["qualified_configurations"]
            or selected["codec"] != "same-s" or qualified["stage1_rescore_selection"] != selected
            or len({snapshot.name, selected["codec_revision"], decision["stage2_codec_revision"],
                    qualified["stage2_codec_revision"], saved["codec_revision"], published["checkpoint_codec_revision"]}) != 1
            or path.name != published["checkpoint_file"] or saved["update"] != UPDATE or report["updates"] != UPDATE
            or report["mode"] != "latent" or report["backbone"] != "residual_mlp" or report["stopped"] is not None
            or report != arm_report
            or any(report["checkpoints"][str(UPDATE)][key] != metrics[key] for key in metrics)
            or float(published["mel_log1p"]) != metrics["mel_log1p"]
            or float(published["spectral_loss_185"]) != metrics["spectral_loss"]
            or float(published["cumulative_training_seconds"]) != saved["train_seconds"]
            or int(published["validation_clips"]) != len(validation["cases"])):
        raise ValueError("The selected 6,000-update checkpoint does not match its Stage 2 records")
    provenance = experiment.read_json(REPORT / "STAGE2_CHECKPOINT_PROVENANCE.json")
    midi_digest = BASE.sha256_file(midi_path)
    if midi_digest != provenance["extracted_encoder_sha256"]:
        raise ValueError("SpanSynth-Edit weights differ from the Stage 2 receipt")
    codec = experiment.Codec("same-s", snapshot)
    midi = load_midi_encoder(midi_path, device=DEVICE)
    width = len(controls.continuous) + len(controls.category_vector((0,) * len(controls.categorical)))
    adapter = adapters.Adapter("latent", "residual_mlp", codec, width, codec.model.latent_dim, midi,
                               MidiEmbeddingCache(formal / "midi-embeddings")).to(DEVICE)
    adapter.network.load_state_dict(saved["adapter"], strict=True)
    adapter.eval().requires_grad_(False)
    return adapter, {"arm": LABEL, "update": UPDATE, "adapter_sha256": BASE.sha256_file(path), "codec_revision": snapshot.name,
                     "codec_config_sha256": BASE.sha256_file(snapshot / "model_config.json"),
                     "codec_weights_sha256": BASE.sha256_file(snapshot / "model.safetensors"),
                     "midi_revision": provenance["revision"], "midi_sha256": midi_digest,
                     "validation_clips": len(validation["cases"]), "device": torch.xpu.get_device_name(),
                     "torch_version": torch.__version__}


def audit_baseline(cases, ledger, roots):
    """Only accept stored unprocessed float32 waveforms matching native receipts."""
    expected = defaultdict(list)
    accepted = Counter()
    legacy = []
    for case in cases:
        case_id = case["case_id"]
        row = experiment.read_json(BASELINE / "cases" / f"{case_id}.json")
        if row["case_hash"] != BASE.canonical_sha256(case):
            raise ValueError(f"Issue 173 case identity changed: {case_id}")
        legacy.append(row["models"]["residual_mlp"]["native_mrstft"])
        for role in ROLES:
            label = f"{case_id}:{role}"
            receipt = ledger.get(label, {})
            if receipt.get("status") == "accepted":
                qa = receipt["qa"]
                expected[(qa["actual_frames"], qa["actual_channels"], qa["audio_float32_sha256"])].append(label)
                accepted[role] += 1
    shapes = {key[:2] for key in expected}
    matches, scanned = set(), Counter()
    for path in sorted({path.resolve() for root in roots for path in root.rglob("*")
                        if path.is_file() and path.suffix.lower() in {".wav", ".npy", ".npz"}}):
        scanned[path.suffix.lower()] += 1
        if path.suffix.lower() == ".wav":
            rate, wave = wavfile.read(path)
            candidates = (wave,) if rate == BASE.SAMPLE_RATE else ()
        elif path.suffix.lower() == ".npy":
            candidates = (np.load(path, mmap_mode="r", allow_pickle=False),)
        else:
            with np.load(path, allow_pickle=False) as archive:
                candidates = tuple(archive[key] for key in archive.files)
        for wave in candidates:
            if wave.dtype.kind == "f" and wave.dtype.itemsize == 4 and wave.shape in shapes:
                digest = experiment.audio_float32_sha256(wave)
                matches.update(expected.get((*wave.shape, digest), ()))
    coverage = Counter(label.rsplit(":", 1)[1] for label in matches)
    matched = sum(all(f"{case['case_id']}:{role}" in matches for role in ROLES) for case in cases)
    return {"planned_cases": len(cases), "accepted_receipts": {role: accepted[role] for role in ROLES}, "matched_cases": matched,
            "matched_waveforms": {role: coverage[role] for role in ROLES}, "files_scanned": dict(scanned),
            "search_roots": [BASE.repo_reference(root, root.name) for root in roots],
            "legacy_mrstft_valid": sum(value is not None for value in legacy),
            "legacy_mrstft_mean": float(np.mean([value for value in legacy if value is not None])) if any(
                value is not None for value in legacy) else None,
            "comparable": matched == len(cases)}


def continuous_pairs(recipes, controls):
    names = [row[0] for row in controls.continuous]
    for row in recipes:
        if row["control"] not in names:
            continue
        original, changed = (BASE.PilotTarget.from_dict(row[key]) for key in ("target", "changed"))
        index = names.index(row["control"])
        altered = [i for i, (left, right) in enumerate(zip(original.continuous, changed.continuous, strict=True))
                   if left != right]
        if (original.categorical != changed.categorical or altered != [index] or not controls.masks(original.categorical)[0][index]
                or any(controls.canonical(patch) != patch for patch in (original, changed))):
            raise ValueError(f"Expected one legal, active continuous change: {row['pair_id']}")
        yield row, original, changed, index


def sampled(measure, wave, seed):
    target = measure(experiment.samples(wave, "cpu"))
    return inversion.sample_frames(target, torch.Generator().manual_seed(seed))


def changes(original, changed):
    def values(item):
        return (value.detach().cpu() for value in (*item["magnitudes"], item["envelope"][:, :2], item["envelope"][:, 2:]))

    return [(torch.log1p(right / .0001) - torch.log1p(left / .0001)).flatten().double()
            for left, right in zip(values(original), values(changed), strict=True)]


def predict_at_fixed_noise(adapter, patch, times, lengths, seed):
    # SAME-S adds decoder noise in eval mode. Use the same draw within a pair.
    device = torch.device(DEVICE)
    with torch.random.fork_rng(devices=[device.index], device_type=device.type):
        torch.random.default_generator.manual_seed(seed)
        torch.xpu.manual_seed(seed)
        return adapter(patch, None, times, lengths)


def measure_pair(row, original, changed, index, *, adapter, controls, measure, artifacts, receipts):
    pair_id = row["pair_id"]
    seed = int(BASE.canonical_sha256(pair_id)[:12], 16)
    native = []
    times = None
    for role, _ in experiment.ROLES:
        files = artifacts[f"{pair_id}-{role}"]
        wave = np.load(files["original_path"], allow_pickle=False)
        label = f"{pair_id}:{role}"
        experiment.require_audio(wave, receipts[label], label)
        measured, frame_times = sampled(measure, wave, seed)
        if times is not None and (not torch.equal(native[0]["lengths"], measured["lengths"])
                                  or any(not torch.equal(a, b) for a, b in zip(times, frame_times, strict=True))):
            raise ValueError(f"Native perturbation and reference frames differ: {label}")
        times = frame_times
        native.append(measured)

    target = inversion.prepare_spectral_target(inversion._target_on_device(native[1], DEVICE))
    adapter.performance = experiment.Performance.from_dict(row["performance"])
    times = tuple(t.to(DEVICE) for t in times)
    start, end = BASE.control_tensor(controls, [original, changed], DEVICE).split(1)
    start.requires_grad_()
    before = predict_at_fixed_noise(adapter, start, times, target["lengths"], seed)
    loss_before = inversion.spectral_loss(before, target)["loss"].sum()
    gradient, = torch.autograd.grad(loss_before, start)
    with torch.no_grad():
        after = predict_at_fixed_noise(adapter, end, times, target["lengths"], seed)
        objective_delta = float(inversion.spectral_loss(after, target)["loss"].sum() - loss_before)
    active = torch.tensor(controls.masks(original.categorical)[0], dtype=torch.bool, device=DEVICE)
    derivative = gradient[0, :len(controls.continuous)]
    finite = bool(derivative.isfinite().all())
    delta = changed.continuous[index] - original.continuous[index]
    native_delta = -float(inversion.spectral_loss(native[0], native[1])["loss"])
    result = {"case_id": pair_id, "root": row["state_id"], "midi_id": row["midi_id"], "midi_style": row["style"],
              "control": row["control"],
              "normalized_change": delta, "gradient_finite": finite, "active_gradient_norm": float(derivative[active].norm()) if finite else None,
              "changed_control_gradient": float(derivative[index]) if finite else None,
              "projected_gradient": float(derivative[index] * delta) if finite else None,
              "surrogate_objective_change": objective_delta, "native_objective_change": native_delta}
    for name, vital, surrogate in zip(FEATURES, changes(*native), changes(before, after), strict=True):
        vital_norm, surrogate_norm = float(vital.norm()), float(surrogate.norm())
        result[f"cosine_{name}"] = float(vital @ surrogate) / (vital_norm * surrogate_norm) if vital_norm and surrogate_norm else None
        result[f"response_ratio_{name}"] = surrogate_norm / vital_norm if vital_norm else None
    return result


def summarize_probes(rows):
    summary = {"pairs": len(rows), "roots": len({row["root"] for row in rows}),
               "midi_performances": len({row["midi_id"] for row in rows}),
               "finite_nonzero_active_gradient": sum(row["gradient_finite"] and row["active_gradient_norm"] > 0 for row in rows),
               "finite_nonzero_changed_control": sum(row["changed_control_gradient"] not in (None, 0) for row in rows),
               "gradient_towards_native_target": sum((row["projected_gradient"] or 0) < 0 for row in rows),
               "surrogate_loss_decreases_after_change": sum(row["surrogate_objective_change"] < 0 for row in rows),
               "native_loss_decreases_after_change": sum(row["native_objective_change"] < 0 for row in rows),
               "gradient_towards_native_target_interval": inversion._bootstrap_interval(
                   rows, [float((row["projected_gradient"] or 0) < 0) for row in rows]),
               "surrogate_loss_decreases_after_change_interval": inversion._bootstrap_interval(
                   rows, [float(row["surrogate_objective_change"] < 0) for row in rows]),
               "feature_changes": {}}
    for name in FEATURES:
        valid = [row for row in rows if row[f"cosine_{name}"] is not None]
        cosine = [row[f"cosine_{name}"] for row in valid]
        ratios = [row[f"response_ratio_{name}"] for row in valid]
        if valid:
            summary["feature_changes"][name] = {"valid": len(valid), "positive": sum(x > 0 for x in cosine),
                                                "mean_cosine": float(np.mean(cosine)),
                                                "crossed_cluster_interval": inversion._bootstrap_interval(valid, cosine),
                                                "median_response_ratio": float(np.median(ratios))}
    return summary


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    progress = inversion.Progress(args.output)
    progress.stage_count = 3
    progress.set("Stage 3 · Audit Issue 173 native baseline", 192, 1)
    frozen = experiment.read_json(BASELINE / "plan.json")
    plan = frozen["plan"]
    published_plan = BASE.TRAINING / "reports/data/issue173_surrogate_model_selection_plan.json.gz"
    if (frozen != json.loads(gzip.decompress(published_plan.read_bytes()))
            or BASE.canonical_sha256(plan) != frozen["id"] or len(plan["evaluation"]["cases"]) != 192):
        raise ValueError("Expected the unchanged 192-case Issue 173 plan")
    ledger = experiment.receipts(BASELINE)
    baseline = audit_baseline(plan["evaluation"]["cases"], ledger, (BASELINE, PREVIEWS, *args.audio_root))
    BASE.write_json(args.output / "baseline-audit.json", baseline)
    coverage = f"{baseline['matched_cases']}/192 complete native audio triples verified"
    if args.audit_only:
        progress.update(192, state="complete" if baseline["comparable"] else "blocked", message=coverage)
        return
    progress.update(192, message=coverage)
    progress.set("Stage 3 · Load frozen 6,000-update checkpoint", 1, 2)
    controls = BASE.SurrogateCodec(BASE.PilotCodec(), expanded=True)
    adapter, checkpoint = verify_checkpoint(args.formal, args.qualification, args.midi_checkpoint, controls)
    BASE.write_json(args.output / "checkpoint.json", checkpoint)
    progress.update(1)

    pairs = list(continuous_pairs(plan["evaluation"]["validation_proxy"]["pair_recipes"], controls))
    validation_receipts = {row["pair_id"]: row for row in experiment.read_json(args.formal / "input-receipts.json")
                           if row["source"] == "issue173" and row["accepted"]}
    artifacts = {row["case"]: row for row in experiment.read_json(args.formal / f"waveforms-{ARM}-{UPDATE}.json")}
    progress.set("Stage 3 · Check patch gradients and signed acoustic changes", len(pairs), 3)
    measure = SpectralTargets()
    rows = []
    for n, pair in enumerate(pairs, 1):
        row = pair[0]
        if BASE.canonical_sha256(row) != validation_receipts[row["pair_id"]]["recipe_sha256"]:
            raise ValueError(f"Stage 2 validation recipe changed: {row['pair_id']}")
        rows.append(measure_pair(*pair, adapter=adapter, controls=controls, measure=measure, artifacts=artifacts, receipts=ledger))
        progress.update(n)
    summary = summarize_probes(rows)
    if any(p.requires_grad or p.grad is not None for module in (adapter, adapter.codec.model) for p in module.parameters()):
        raise ValueError("A model weight was left trainable")
    BASE.write_json(args.output / "qualification.json", {"summary": summary, "cases": rows, "spectral_spec": spectral_spec(),
                                                         "seed": "first 12 hex digits of canonical SHA-256(pair ID)"
                                                                 " for frame selection and shared decoder noise"})
    blockers = []
    if not baseline["comparable"]:
        blockers.append("Native Issue 173 baseline audio is missing or differs from its receipts")
    if summary["finite_nonzero_changed_control"] != len(pairs):
        blockers.append("At least one perturbation lacks a finite nonzero gradient for the changed control")
    progress.update(len(pairs), state="blocked" if blockers else "complete",
                    message=". ".join(blockers) or "Native baseline and continuous gradient checks verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, help="completed SAME-S Stage 2 directory")
    parser.add_argument("--qualification", type=Path, help="SAME-S qualification decisions JSON")
    parser.add_argument("--midi-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true", help="verify native baseline audio without loading checkpoints")
    parser.add_argument("--audio-root", action="append", type=Path, default=[], help="additional float32 WAV or NumPy audio directory")
    args = parser.parse_args()
    if not args.audit_only and not all((args.formal, args.qualification, args.midi_checkpoint)):
        parser.error("checkpoint qualification requires --formal, --qualification and --midi-checkpoint")
    if any(not path.is_dir() for path in args.audio_root):
        parser.error("each --audio-root must be an existing directory")
    run(args)


if __name__ == "__main__":
    main()
