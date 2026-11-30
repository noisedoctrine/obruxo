"""Evaluate five frozen surrogates on the 64-case Stage 3 Vital panel."""

import argparse
import csv
from pathlib import Path
import random
import shutil
from time import perf_counter

import numpy as np
import torch

import issue187_surrogate_adapters as adapters
import run_issue187_latent_inversion as latent
import run_issue187_matched_inversion as matched
import run_issue187_stage3 as stage3
import run_surrogate_model_selection as inversion
from obruxo_training.issue187_stage2 import MidiEmbeddingCache, load_midi_encoder


BASE, DEVICE, EX = stage3.BASE, stage3.DEVICE, stage3.experiment
PANEL_SEED, ADDED_CASES = 188, 48
DIRECT = "direct_mlp"
SPECS = {
    "mlp_same_s_latent": ("same-s", "residual_mlp", 6000),
    "transformer_same_s_latent": ("same-s", "transformer", 6000),
    "mlp_same_l_latent": ("same-l-embedded", "residual_mlp", 5500),
    "transformer_same_l_latent": ("same-l-embedded", "transformer", 3000),
}
ARMS = (DIRECT, *SPECS)
LABELS = {DIRECT: "Direct MLP", **{arm: adapters.configuration_name(f"latent-{backbone}", family)
                                  for arm, (family, backbone, _) in SPECS.items()}}


def select_cases(held_out, pilots):
    used_roots = {case["state_id"] for case in pilots}
    remaining = sorted(held_out, key=lambda case: case["case_id"])
    random.Random(PANEL_SEED).shuffle(remaining)
    extra = []
    for case in remaining:
        if case["state_id"] not in used_roots:
            extra.append(case)
            used_roots.add(case["state_id"])
            if len(extra) == ADDED_CASES:
                return [*pilots, *extra]
    raise ValueError("Expected 48 additional distinct held-out patch roots")


def load_adapters(args, codec, pilot, *, specs=SPECS, midi_source=None):
    snapshots = {"same-s": EX.CHECKPOINTS["same-s"], "same-l-embedded": EX.GENERATORS["same-l"]}
    formal = {name: getattr(args, field) for name, field in (("same-s", "same_s_formal"), ("same-l-embedded", "same_l_formal"))
              if any(family == name for family, _, _ in specs.values())}
    decisions = {name: EX.read_json(path / "decisions.json") for name, path in formal.items()}
    midi_digest = BASE.sha256_file(args.midi_checkpoint)
    if midi_digest != pilot["mlp_same_s"]["midi_sha256"]:
        raise ValueError("MIDI encoder differs from the verified pilot")
    device = torch.xpu.get_device_name()
    if (device, torch.__version__) != (pilot["mlp_same_s"]["device"], pilot["mlp_same_s"]["torch_version"]):
        raise ValueError("Expected the pilot GPU and PyTorch runtime for timing comparisons")
    midi = load_midi_encoder(args.midi_checkpoint, device=DEVICE).eval().requires_grad_(False)
    cache = MidiEmbeddingCache(args.output / "midi-embeddings")
    cache.directory.mkdir(exist_ok=True)
    for path in ((midi_source or args.pilot) / "midi-embeddings").glob("*.pt"):
        if not (cache.directory / path.name).exists():
            shutil.copyfile(path, cache.directory / path.name)
    with (stage3.REPORT / "STAGE2_TRAINING_TIME.csv").open(encoding="utf-8", newline="") as stream:
        published = {(row["arm"], int(row["updates"])): row for row in csv.DictReader(stream)}
    encoders, loaded, provenance = {}, {}, {}
    for arm, (family, backbone, update) in specs.items():
        snapshot = snapshots[family]
        name = f"latent-{backbone}"
        run = formal[family]
        path = run / f"adapter-{name}-{update}.pt"
        record = published[LABELS[arm], update]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        validation = EX.read_json(run / f"validation-{name}-{update}.json")
        metrics = saved["report"]["checkpoints"][str(update)]
        if (saved["update"] != update or saved["report"]["mode"] != "latent" or saved["report"]["backbone"] != backbone
                or len({snapshot.name, record["checkpoint_codec_revision"], saved["codec_revision"],
                        decisions[family]["stage2_codec_revision"]}) != 1
                or record["checkpoint_file"] != path.name or len(validation["cases"]) != int(record["validation_clips"])
                or any(metrics[k] != float(record[c]) or metrics[k] != validation["metrics"][k]
                       for k, c in (("mel_log1p", "mel_log1p"), ("spectral_loss", "spectral_loss_185")))):
            raise ValueError(f"Checkpoint disagrees with the published validation records: {arm}")
        if family not in encoders:
            encoders[family] = EX.Codec(family, snapshot)
        audio_codec = encoders[family]
        adapter = adapters.Adapter("latent", backbone, audio_codec, codec.width, audio_codec.model.latent_dim, midi, cache)
        adapter.network.load_state_dict(saved["adapter"], strict=True)
        loaded[arm] = adapter.to(DEVICE).eval().requires_grad_(False)
        provenance[arm] = {"update": update, "checkpoint_sha256": BASE.sha256_file(path), "codec_revision": snapshot.name,
                           "codec_config_sha256": BASE.sha256_file(snapshot / "model_config.json"), "midi_sha256": midi_digest}
    reused = provenance[latent.ARM]
    if (reused["checkpoint_sha256"] != pilot["mlp_same_s"]["adapter_sha256"]
            or reused["codec_config_sha256"] != pilot["mlp_same_s"]["codec_config_sha256"]
            or BASE.sha256_file(snapshots["same-s"] / "model.safetensors") != pilot["mlp_same_s"]["codec_weights_sha256"]):
        raise ValueError("The retained SAME-S result must use the identical checkpoint, codec and MIDI encoder")
    return loaded, provenance


def cache_wave(path, receipt, label):
    if receipt["status"] != "accepted":
        raise ValueError(f"Native render failed QA: {label} ({receipt['status']})")
    wave = np.load(path, allow_pickle=False)
    EX.require_audio(wave, receipt, label)
    return wave


def run_case(case, index, saved_pilot, args, renderer, run_ledger, provenance, direct, loaded, codec, policy, *, arms=ARMS):
    case_id = case["case_id"]
    case_hash = BASE.canonical_sha256(case)
    performance = inversion.Performance.from_dict(case["performance"])
    result_path = args.output / "cases" / f"{case_id}.json"
    row = (EX.read_json(result_path) if result_path.exists() else
           {"case_id": case_id, "case_sha256": case_hash, "root": case["state_id"], "midi_id": case["midi_id"],
            "midi_style": case["style"], "pilot": saved_pilot is not None,
            "arms": {name: saved_pilot["arms"][name] for name in (DIRECT, latent.ARM)} if saved_pilot else {}})
    if row["case_sha256"] != case_hash or (saved_pilot and saved_pilot["case_sha256"] != case_hash):
        raise ValueError(f"Case recipe changed: {case_id}")
    if "initial" in row and all("native" in row["arms"].get(name, {}) for name in arms):
        return row

    def render_audio(items):
        waves = {}
        needed = []
        for name, patch in items:
            label = f"{case_id}:{name}"
            path = args.output / "audio" / f"{case_id}-{name}.npy"
            if path.is_file() and label in run_ledger:
                waves[name] = cache_wave(path, run_ledger[label], label)
            else:
                needed.append((name, patch, label, path))
        if needed:
            outcomes = renderer([(label, patch, performance) for _, patch, label, _ in needed])
            for (name, _, label, path), (wave, receipt) in zip(needed, outcomes, strict=True):
                if receipt["status"] != "accepted" or wave is None:
                    raise ValueError(f"Native render failed QA: {label} ({receipt['status']}, {receipt.get('reason')})")
                if {k: v for k, v in receipt["provenance"].items() if k != "request_id"} != provenance:
                    raise ValueError(f"Native renderer settings changed: {label}")
                EX.require_audio(wave, receipt, label)
                np.save(path, wave, allow_pickle=False)
                waves[name] = wave
                run_ledger[label] = receipt
        return waves

    if saved_pilot:
        target_path = args.pilot / "audio" / f"{case_id}-target.npy"
        source = cache_wave(target_path, args.pilot_receipts[f"{case_id}:target"], f"{case_id}:target")
        row["initial"] = saved_pilot["initial"]
    else:
        target = BASE.PilotTarget.from_dict(case["target"])
        start = codec.canonical(BASE.PilotTarget(codec.defaults, (0,) * len(codec.categorical)))
        waves = render_audio((("target", target), ("initial", start)))
        source = waves["target"]

    seed = int(BASE.canonical_sha256(case_id)[:12], 16)
    sampled_source, _ = stage3.sampled(inversion.SpectralTargets(), source, seed)
    if "initial" not in row:
        row["initial"] = matched.native_scores(source, waves["initial"], case_id, sampled_source)
        BASE.write_json(result_path, row)

    offset = index % len(arms)
    order = arms[offset:] + arms[:offset]
    encodings = {}
    steps = policy["steps"]
    if any(name in loaded and name not in row["arms"] for name in arms):
        # Both families use the same frozen MIDI encoder, with warm disk embeddings as in the latent pilot.
        next(iter(loaded.values())).midi(performance, len(source))
    for name in order:
        if name in row["arms"]:
            continue
        if name == DIRECT:
            sampled, times, played = inversion._inversion_inputs(case_id, source, performance, DEVICE)
            torch.xpu.synchronize()
            began = perf_counter()
            patch, cost = inversion._choose_patch(direct, codec, sampled, times, played, steps=steps)
            torch.xpu.synchronize()
            seconds = perf_counter() - began
            encode_seconds = 0.
        else:
            model = loaded[name]
            family = model.codec.name
            if family not in encodings:
                encodings[family] = latent.encode_target(model, source)
            target, encode_seconds = encodings[family]
            patch, cost, seconds = latent.optimize_latents(model, codec, performance, len(source), target, steps)
        if codec.canonical(patch) != patch:
            raise ValueError(f"Illegal optimized patch: {case_id}:{name}")
        row["arms"][name] = {"patch": patch.to_dict(), "optimizer": cost, "optimization_wall_seconds": seconds,
                             "target_encoding_seconds": encode_seconds, "encode_and_optimize_wall_seconds": seconds + encode_seconds}
        BASE.write_json(result_path, row)

    pending = [(n, BASE.PilotTarget.from_dict(row["arms"][n]["patch"])) for n in order if "native" not in row["arms"][n]]
    for name, candidate in render_audio(pending).items():
        row["arms"][name]["native"] = matched.native_scores(source, candidate, case_id, sampled_source)
        BASE.write_json(result_path, row)
    return row


def run(args, progress):
    frozen = EX.read_json(stage3.BASELINE / "plan.json")
    evaluation = frozen["plan"]["evaluation"]
    policy = evaluation["optimizer"]
    pilot = EX.read_json(args.pilot / "manifest.json")
    latent_manifest = EX.read_json(args.latent_pilot / "manifest.json")
    pilot_rows = EX.read_json(args.latent_pilot / "cases.json")
    if (frozen["id"] != BASE.canonical_sha256(frozen["plan"]) or frozen["id"] != pilot["source_plan_sha256"]
            or len(evaluation["cases"]) != 192 or len(pilot["cases"]) != matched.CASE_COUNT
            or len(pilot_rows) != matched.CASE_COUNT or policy != pilot["optimization_policy"]
            or latent_manifest["pilot_manifest_sha256"] != BASE.sha256_file(args.pilot / "manifest.json")
            or latent_manifest["cases"] != pilot["cases"] or latent_manifest["new_arm"] != latent.ARM):
        raise ValueError("Expected the unchanged held-out plan and both completed pilot runs")
    pilot_by_id = {row["case_id"]: row for row in pilot_rows}
    cases = select_cases(evaluation["cases"], pilot["cases"])
    codec = BASE.SurrogateCodec(BASE.PilotCodec(), expanded=True)
    if (policy["steps"] != 16 or policy["refined_category_count"] != 6 or policy["learning_rate"] != inversion.OPTIMIZER_LR
            or policy["normalized_radius"] != inversion.OPTIMIZER_RADIUS
            or policy["legal_category_shortlist"] != [list(choices) for choices in inversion.candidate_categories(codec)]):
        raise ValueError("Optimizer differs from the original pilot policy")
    args.pilot_receipts = EX.receipts(args.pilot)
    latent_receipts = EX.receipts(args.latent_pilot)
    for case in pilot["cases"]:
        case_id = case["case_id"]
        row = pilot_by_id[case_id]
        if not row["valid"] or row["case_sha256"] != BASE.canonical_sha256(case):
            raise ValueError(f"Expected matching pilot results for {case_id}")
        for name, directory, ledger in (("initial", args.pilot, args.pilot_receipts), (DIRECT, args.pilot, args.pilot_receipts),
                                        (latent.ARM, args.latent_pilot, latent_receipts)):
            label = f"{case_id}:{name}"
            cache_wave(directory / "audio" / f"{case_id}-{name}.npy", ledger[label], label)
    prior_settings = next(iter(args.pilot_receipts.values()))["provenance"]
    provenance = {k: v for k, v in prior_settings.items() if k != "request_id"}
    progress.set("Verify frozen checkpoints and 64-case panel", 2, 1)
    if BASE.sha256_file(args.direct_checkpoint) != pilot["direct_mlp"]["checkpoint_sha256"]:
        raise ValueError("Direct MLP checkpoint differs from the retained pilot")
    direct = matched.load_direct(args.direct_checkpoint, codec, frozen["id"])
    progress.update(1)
    loaded, checkpoints = load_adapters(args, codec, pilot)
    manifest = {"seed": PANEL_SEED, "pilot_seed": pilot["seed"], "source_plan_sha256": frozen["id"], "cases": cases,
                "optimization_policy": policy, "checkpoints": {DIRECT: pilot[DIRECT], **checkpoints},
                "renderer": provenance, "device": pilot["mlp_same_s"]["device"], "torch": torch.__version__}
    path = args.output / "manifest.json"
    if path.exists() and EX.read_json(path) != manifest:
        raise ValueError("Output belongs to a different run")
    BASE.write_json(path, manifest)
    progress.update(2)
    for name in ("audio", "cases"):
        (args.output / name).mkdir(exist_ok=True)
    run_ledger = EX.receipts(args.output) if (args.output / "renders.jsonl").is_file() else {}
    progress.set("Run missing arm-case combinations and score native Vital audio", len(cases), 2)
    rows = []
    with inversion.native_session(args.output, codec, 4) as renderer:
        for index, case in enumerate(cases):
            rows.append(run_case(case, index, pilot_by_id.get(case["case_id"]), args, renderer, run_ledger,
                                 provenance, direct, loaded, codec, policy))
            progress.update(index + 1, log=True, message=case["case_id"])
    BASE.write_json(args.output / "cases.json", rows)
    progress.update(len(rows), state="complete", message=f"{len(rows)}/{len(cases)} five-way cases scored")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "latent-pilot", "direct-checkpoint", "same-s-formal", "same-l-formal", "midi-checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    progress = inversion.Progress(args.output)
    progress.stage_count = 2
    try:
        run(args, progress)
    except Exception as exc:
        progress.failures += 1
        progress.update(progress.done, state="failed", message=str(exc))
        raise


if __name__ == "__main__":
    main()
