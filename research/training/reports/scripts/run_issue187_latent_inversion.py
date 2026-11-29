"""Test training-aligned SAME-S latent MSE on the existing matched Vital pilot."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import run_issue187_matched_inversion as matched
import run_issue187_stage3 as stage3
import run_surrogate_model_selection as inversion
from obruxo_training.issue187_stage2 import MidiEmbeddingCache, trim_same_s_encoder_padding


BASE = stage3.BASE
DEVICE = stage3.DEVICE
ARM = "mlp_same_s_latent"


@torch.no_grad()
def encode_audio(adapter, wave):
    codec = adapter.codec
    frames = math.ceil(len(wave) / codec.hop)
    latent = codec.encode(stage3.experiment.samples(wave, DEVICE))
    if codec.name == "same-s":
        latent = trim_same_s_encoder_padding(latent, frames)
        if latent.shape[-1] != frames:
            raise ValueError("SAME-S target does not match the training latent grid")
    if latent.ndim != 3 or latent.shape[:2] != (1, adapter.latent_dim) or not torch.isfinite(latent).all():
        raise ValueError("Expected finite codec latents with the adapter's training width")
    return latent


def encode_target(adapter, wave):
    torch.xpu.synchronize()
    began = perf_counter()
    target = encode_audio(adapter, wave)
    torch.xpu.synchronize()
    return target, perf_counter() - began


def optimize_latents(adapter, codec, performance, length, target, steps):
    lengths = torch.tensor([length], device=DEVICE)
    midi = None

    def scores(controls):
        nonlocal midi
        if midi is None:
            midi = adapter.midi(performance, length)
        predicted = adapter.representation(controls, midi.expand(len(controls), -1, -1), lengths, target.shape[-1])
        return (predicted - target).square().mean(dim=(1, 2))

    torch.xpu.synchronize()
    began = perf_counter()
    patch, cost = inversion._search_patch(scores, codec, torch.device(DEVICE), steps=steps)
    torch.xpu.synchronize()
    return patch, cost, perf_counter() - began


def run_case(case, original, adapter, codec, steps, prior, ledger, render, output):
    case_id = case["case_id"]
    waves = {}
    for role in ("target", "initial"):
        label = f"{case_id}:{role}"
        wave = np.load(prior / "audio" / f"{case_id}-{role}.npy", allow_pickle=False)
        if ledger[label]["status"] != "accepted":
            raise ValueError(f"Expected an accepted native render for {label}")
        stage3.experiment.require_audio(wave, ledger[label], label)
        waves[role] = wave
    source, initial = waves["target"], waves["initial"]
    performance = inversion.Performance.from_dict(case["performance"])
    target, encoding_seconds = encode_target(adapter, source)
    patch, cost, optimization_seconds = optimize_latents(adapter, codec, performance, len(source), target, steps)
    if codec.canonical(patch) != patch:
        raise ValueError(f"Latent inversion produced an illegal patch: {case_id}")
    began = perf_counter()
    (wave, receipt), = render([(f"{case_id}:{ARM}", patch, performance)])
    render_seconds = perf_counter() - began
    if wave is None or receipt["status"] != "accepted" or wave.shape != source.shape:
        raise ValueError(f"Native render rejected or misaligned: {case_id} ({receipt['status']})")
    stage3.experiment.require_audio(wave, receipt, f"{case_id}:{ARM}")
    old_provenance = ledger[f"{case_id}:target"]["provenance"]
    if any(receipt["provenance"].get(key) != value for key, value in old_provenance.items() if key != "request_id"):
        raise ValueError(f"Native renderer provenance changed: {case_id}")
    np.save(output / "audio" / f"{case_id}-{ARM}.npy", wave, allow_pickle=False)

    began = perf_counter()
    seed = int(BASE.canonical_sha256(case_id)[:12], 16)
    sampled_source, _ = stage3.sampled(inversion.SpectralTargets(), source, seed)
    native = matched.native_scores(source, wave, case_id, sampled_source)
    native_latent_initial = float((encode_audio(adapter, initial) - target).square().mean())
    native_latent_final = float((encode_audio(adapter, wave) - target).square().mean())
    return {**original, "latent_target_frames": target.shape[-1], "latent_target_encoding_seconds": encoding_seconds,
            "latent_native_render_seconds": render_seconds, "latent_scoring_seconds": perf_counter() - began,
            "arms": {**original["arms"], ARM: {
                "patch": patch.to_dict(), "optimizer": cost, "optimization_wall_seconds": optimization_seconds,
                "encode_and_optimize_wall_seconds": encoding_seconds + optimization_seconds,
                "native": native, "improvement": {key: original["initial"][key] - value for key, value in native.items()},
                "native_latent_mse_initial": native_latent_initial, "native_latent_mse_final": native_latent_final}}}


def run(args, progress):
    manifest = stage3.experiment.read_json(args.pilot / "manifest.json")
    cases = manifest["cases"]
    original_rows = stage3.experiment.read_json(args.pilot / "cases.json")
    if (len(cases) != matched.CASE_COUNT or len(original_rows) != len(cases)
            or any(not row["valid"] or row["case_sha256"] != BASE.canonical_sha256(case)
                   for case, row in zip(cases, original_rows, strict=True))):
        raise ValueError("Expected the completed 16-case matched pilot with unchanged recipes")
    codec = BASE.SurrogateCodec(BASE.PilotCodec(), expanded=True)
    policy = manifest["optimization_policy"]
    if (policy["steps"] != 16 or policy["learning_rate"] != inversion.OPTIMIZER_LR
            or policy["normalized_radius"] != inversion.OPTIMIZER_RADIUS or policy["refined_category_count"] != 6
            or policy["legal_category_shortlist"] != [list(choices) for choices in inversion.candidate_categories(codec)]):
        raise ValueError("Search budget differs from the matched pilot")
    progress.set("Load frozen SAME-S and verify matched pilot", 1, 1)
    adapter, provenance = stage3.verify_checkpoint(args.formal, args.qualification, args.midi_checkpoint, codec)
    if provenance != manifest["mlp_same_s"]:
        raise ValueError("SAME-S checkpoint or runtime differs from the matched pilot")
    adapter.midi_cache = MidiEmbeddingCache(args.pilot / "midi-embeddings")
    ledger = stage3.experiment.receipts(args.pilot)
    BASE.write_json(args.output / "manifest.json", {**manifest, "new_arm": ARM, "objective": "raw SAME-S latent MSE",
                                                     "pilot_manifest_sha256": BASE.sha256_file(args.pilot / "manifest.json")})
    (args.output / "audio").mkdir(exist_ok=True)
    (args.output / "cases").mkdir(exist_ok=True)
    progress.update(1)
    progress.set("Optimize latents and render recovered Vital patches", len(cases), 2)
    rows = []
    with inversion.native_session(args.output, codec, 1) as render:
        for index, (case, original) in enumerate(zip(cases, original_rows, strict=True), 1):
            row = run_case(case, original, adapter, codec, policy["steps"], args.pilot, ledger, render, args.output)
            BASE.write_json(args.output / "cases" / f"{case['case_id']}.json", row)
            rows.append(row)
            progress.update(index, log=True, message=case["case_id"])
    BASE.write_json(args.output / "cases.json", rows)
    progress.update(len(rows), state="complete", message=f"{len(rows)}/{len(cases)} scored cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "formal", "qualification", "midi-checkpoint", "output"):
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
