"""Compare the two frozen Issue 187 surrogates on a fresh 16-case Vital render panel."""

import argparse
from functools import partial
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

import run_issue187_stage3 as stage3
import run_surrogate_model_selection as inversion
from obruxo_training.flow_matching import one_resolution_spectral_loss
from obruxo_training.issue187_stage2 import MidiEmbeddingCache
from obruxo_training.reconstruction_metrics import waveform_scores
from obruxo_training.surrogate_backbones import VitalSurrogate


BASE = stage3.BASE
DEVICE = stage3.DEVICE
SEED = 187
CASE_COUNT = 16
ARMS = ("direct_mlp", "mlp_same_s")


def load_direct(checkpoint, codec, plan_id):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (saved["plan_id"], saved["stage"], saved["backbone"], saved["step"], saved["seed"]) != (
        plan_id, "expanded-independent-seed", "residual_mlp", 4000, 174,
    ):
        raise ValueError("Expected the frozen 4,000-update Issue 173 direct residual MLP")
    model = VitalSurrogate("residual_mlp", codec.width)
    model.load_state_dict(saved["model"], strict=True)
    return model.to(DEVICE).eval().requires_grad_(False)


def native_scores(source, candidate, case_id, sampled_source):
    if candidate.shape != source.shape:
        raise ValueError(f"Native render is not sample-aligned: {case_id}")
    seed = int(BASE.canonical_sha256(case_id)[:12], 16)
    sampled_candidate, _ = stage3.sampled(inversion.SpectralTargets(), candidate, seed)
    magnitudes = sampled_candidate["magnitudes"][1]
    shared = one_resolution_spectral_loss(magnitudes, sampled_source["magnitudes"][1], sampled_source["masks"][1])
    return {"mel_log1p": waveform_scores(source, candidate)["mel_log1p"], "shared_spectral_loss": float(shared["loss"]),
            "spectral_envelope_loss": float(inversion.spectral_loss(sampled_candidate, sampled_source)["loss"])}


def compare_case(case, index, direct, adapter, codec, steps, render, output):
    case_id = case["case_id"]
    target = BASE.PilotTarget.from_dict(case["target"])
    initial = codec.canonical(BASE.PilotTarget(codec.defaults, (0,) * len(codec.categorical)))
    performance = inversion.Performance.from_dict(case["performance"])
    roles = [("target", target), ("initial", initial)]
    row = {"case_id": case_id, "root": case["state_id"], "midi_id": case["midi_id"], "midi_style": case["style"],
           "case_sha256": BASE.canonical_sha256(case), "valid": False, "render_qa": {}, "arms": {}}

    def native(items):
        start = perf_counter()
        outcomes = render([(f"{case_id}:{name}", patch, performance) for name, patch in items])
        row["native_render_seconds"] = row.get("native_render_seconds", 0.) + perf_counter() - start
        waves = {}
        for (name, _), (wave, receipt) in zip(items, outcomes, strict=True):
            row["render_qa"][name] = receipt["status"]
            if wave is not None and receipt["status"] == "accepted":
                digest = stage3.experiment.audio_float32_sha256(wave)
                if digest != receipt["qa"]["audio_float32_sha256"]:
                    raise ValueError(f"Native receipt does not match the returned audio: {case_id}:{name}")
                np.save(output / f"{case_id}-{name}.npy", wave, allow_pickle=False)
                waves[name] = wave
        return waves

    input_waves = native(roles)
    if len(input_waves) != len(roles):
        return row
    source, start = input_waves["target"], input_waves["initial"]
    sampled, times, played = inversion._inversion_inputs(case_id, source, performance, DEVICE)
    adapter.performance = performance
    seed = int(BASE.canonical_sha256(case_id)[:12], 16)
    models = {"direct_mlp": direct, "mlp_same_s": partial(adapter, decoder_seed=seed, midi_by_length={})}
    order = ARMS if index % 2 == 0 else ARMS[::-1]
    row["optimization_order"] = list(order)
    optimized = []
    for name in order:
        torch.xpu.synchronize()
        began = perf_counter()
        patch, cost = inversion._choose_patch(models[name], codec, sampled, times, played, steps=steps)
        torch.xpu.synchronize()
        elapsed = perf_counter() - began
        if codec.canonical(patch) != patch:
            raise ValueError(f"Inversion returned an illegal patch: {case_id}:{name}")
        row["arms"][name] = {"patch": patch.to_dict(), "optimization_wall_seconds": elapsed, "optimizer": cost}
        optimized.append((name, patch))
    candidates = native(optimized)
    began = perf_counter()
    sampled_source = inversion._target_on_device({key: value for key, value in sampled.items() if key != "_loss_reference"}, "cpu")
    row["initial"] = native_scores(source, start, case_id, sampled_source)
    for name, candidate in candidates.items():
        scores = native_scores(source, candidate, case_id, sampled_source)
        row["arms"][name]["native"] = scores
        row["arms"][name]["improvement"] = {key: row["initial"][key] - value for key, value in scores.items()}
    row["scoring_seconds"] = perf_counter() - began
    row["valid"] = len(candidates) == len(ARMS)
    return row


def run(args, progress):
    frozen = stage3.experiment.read_json(stage3.BASELINE / "plan.json")
    plan = frozen["plan"]
    evaluation = plan["evaluation"]
    if BASE.canonical_sha256(plan) != frozen["id"] or len(evaluation["cases"]) != 192:
        raise ValueError("The held-out Issue 173 recipe panel changed")
    cases = random.Random(SEED).sample(sorted(evaluation["cases"], key=lambda case: case["case_id"]), CASE_COUNT)
    codec = BASE.SurrogateCodec(BASE.PilotCodec(), expanded=True)
    policy = evaluation["optimizer"]
    if (policy["steps"] != 16 or policy["learning_rate"] != inversion.OPTIMIZER_LR
            or policy["normalized_radius"] != inversion.OPTIMIZER_RADIUS or policy["refined_category_count"] != 6
            or policy["legal_category_shortlist"] != [list(choices) for choices in inversion.candidate_categories(codec)]):
        raise ValueError("Patch search does not match the recorded Issue 173 inversion policy")
    progress.set("Load frozen checkpoints", 2, 1)
    direct = load_direct(args.direct_checkpoint, codec, frozen["id"])
    progress.update(1)
    adapter, provenance = stage3.verify_checkpoint(args.formal, args.qualification, args.midi_checkpoint, codec)
    adapter.midi_cache = MidiEmbeddingCache(args.output / "midi-embeddings")
    manifest = {"seed": SEED, "source_plan_sha256": frozen["id"], "cases": cases, "optimization_policy": policy,
                "direct_mlp": {"update": 4000, "checkpoint_sha256": BASE.sha256_file(args.direct_checkpoint)},
                "mlp_same_s": provenance}
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and stage3.experiment.read_json(manifest_path) != manifest:
        raise ValueError("Output directory belongs to a different comparison")
    BASE.write_json(manifest_path, manifest)
    progress.update(2)
    audio, results = (args.output / name for name in ("audio", "cases"))
    audio.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    progress.set("Fresh Vital rendering, patch optimization and scoring", CASE_COUNT, 2)
    rows = []
    with inversion.native_session(args.output, codec, 1) as render:
        for index, case in enumerate(cases):
            path = results / f"{case['case_id']}.json"
            row = (stage3.experiment.read_json(path) if path.exists()
                   else compare_case(case, index, direct, adapter, codec, policy["steps"], render, audio))
            BASE.write_json(path, row)
            rows.append(row)
            progress.failures += int(not row["valid"])
            progress.update(index + 1, log=True, message=case["case_id"])
    BASE.write_json(args.output / "cases.json", rows)
    progress.update(CASE_COUNT, state="complete", message=f"{CASE_COUNT - progress.failures}/{CASE_COUNT} scored pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("direct-checkpoint", "formal", "qualification", "midi-checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    progress = inversion.Progress(args.output)
    progress.stage_count = 2
    try:
        run(args, progress)
    except Exception as exc:
        progress.update(progress.done, state="failed", message=str(exc))
        raise


if __name__ == "__main__":
    main()
