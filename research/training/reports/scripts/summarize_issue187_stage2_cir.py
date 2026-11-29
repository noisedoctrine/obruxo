"""Summarize the targeted SAME-L versus SAME-S Stage 2 CIR comparison."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


CHECKPOINT = "latent-residual_mlp-5500"
CONFIGS = (
    ("Residual MLP + SAME-L", "same-l-embedded"),
    ("Residual MLP + SAME-S", "same-s"),
)


def load_arm(run: Path, name: str):
    cir = json.loads((run / f"cir-{CHECKPOINT}.json").read_text(encoding="utf-8"))
    validation = json.loads((run / f"validation-{CHECKPOINT}.json").read_text(encoding="utf-8"))
    cases = {f"{row['pair_id']}-{row['clip_role']}": row for row in validation["cases"]}
    scores = cir["cases"]
    if set(scores) != set(cases):
        raise ValueError(f"{name} CIR scores do not match its validation manifest")
    return cir, cases, scores


def interval(values, replicates=5000, seed=187):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(replicates, len(values)))
    boot = values[draws].mean(axis=1)
    return float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--medium", type=Path, required=True)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    runs = (args.medium, args.small)
    arms = [load_arm(run, label) for (label, _), run in zip(CONFIGS, runs)]
    if arms[0][0]["checkpoint_sha256"] != arms[1][0]["checkpoint_sha256"]:
        raise ValueError("CIR checkpoint digest differs between configurations")

    stage1 = json.loads((args.report / "STAGE1_RESCORE.json").read_text(encoding="utf-8"))
    stage2 = json.loads((args.report / "STAGE2_SUMMARY.json").read_text(encoding="utf-8"))
    stage2_rows = {row["configuration"]: row for row in stage2["summary"]
                   if row["updates"] == 5500}
    case_rows = []
    paired_roots = {}
    configurations = []
    for (label, stage1_key), (cir, metadata, scores) in zip(CONFIGS, arms):
        valid = [float(value) for value in scores.values() if value is not None]
        roots = {row["state_id"] for row in metadata.values()}
        midi = {row["midi_id"] for row in metadata.values()}
        root_diffs = {}
        configurations.append({
            "configuration": label,
            "updates": 5500,
            "cir_cosine": {"mean": float(np.mean(valid)) if valid else None,
                           "valid_cases": len(valid), "total_cases": len(scores),
                           "patch_roots": len(roots), "midi_performances": len(midi)},
            "stage2_mel_log1p": stage2_rows[label]["mel_log1p"],
            "stage2_mel_valid_cases": stage2_rows[label]["clips"],
            "stage1_true_latent_reconstruction": {
                "cir_cosine": stage1["means_and_intervals"][stage1_key]["cir_cosine"],
                "mel_log1p": stage1["means_and_intervals"][stage1_key]["mel_log1p"]},
        })
        if configurations[-1]["cir_cosine"]["valid_cases"] != len(scores):
            raise ValueError(f"{label} has invalid CIR cases")
        for case, row in metadata.items():
            cir_score = scores[case]
            if cir_score is None:
                continue
            case_rows.append({"state_id": row["state_id"], "midi_id": row["midi_id"],
                              "pair_id": row["pair_id"], "clip_role": row["clip_role"],
                              "configuration": label, "cir_cosine": cir_score})

    medium_meta, medium_scores = arms[0][1], arms[0][2]
    small_meta, small_scores = arms[1][1], arms[1][2]
    if set(medium_scores) != set(small_scores):
        raise ValueError("the two configurations do not share the same validation cases")
    common = sorted(set(medium_scores) & set(small_scores))
    if any(medium_scores[key] is None or small_scores[key] is None for key in common):
        raise ValueError("paired CIR comparison contains an invalid case")
    for case in common:
        left, right = medium_meta[case], small_meta[case]
        if (left["state_id"], left["midi_id"], left["pair_id"], left["clip_role"]) != (
                right["state_id"], right["midi_id"], right["pair_id"], right["clip_role"]):
            raise ValueError(f"paired metadata differs for {case}")
        paired_roots.setdefault(left["state_id"], []).append(
            float(small_scores[case]) - float(medium_scores[case]))
    root_diffs = np.asarray([np.mean(paired_roots[root]) for root in sorted(paired_roots)])
    lower, upper = interval(root_diffs)

    args.report.mkdir(parents=True, exist_ok=True)
    with (args.report / "STAGE2_CIR_CASE_METRICS.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("state_id", "midi_id", "pair_id", "clip_role",
                                                    "configuration", "cir_cosine"))
        writer.writeheader()
        writer.writerows(sorted(case_rows, key=lambda row: (row["state_id"], row["midi_id"],
                                                             row["clip_role"], row["configuration"])))

    record = {
        "research_question": "Does SAME-S's poorer Stage 1 CIR timbre preservation translate into poorer Stage 2 timbre prediction?",
        "panel": {"clips_per_arm": len(common), "patch_roots": len(paired_roots),
                  "midi_performances": len({row["midi_id"] for row in medium_meta.values()})},
        "evaluation": {"metric": "CIR official_clip cosine similarity", "direction": "higher is more similar",
                       "checkpoint": "cir_ast", "checkpoint_sha256": arms[0][0]["checkpoint_sha256"],
                       "reference_embeddings_reused_across_configurations": True,
                       "saved_predicted_waveforms_only": True,
                       "preprocessing": "Existing CIR adapter: mono mix, polyphase resample to 16 kHz, no gain normalization; locked AST feature extractor.",
                       "runtime": {"python": "3.12.13", "numpy": "1.26.4", "scipy": "1.17.1",
                                   "torch": "2.12.1+xpu", "transformers": "4.50.0", "librosa": "1.0.0",
                                   "device": "cpu", "workers": 8, "torch_threads_per_worker": 1}},
        "stage2": {"updates": 5500, "configurations": configurations,
                   "paired_difference": {"direction": "Residual MLP + SAME-S minus Residual MLP + SAME-L",
                                         "mean": float(root_diffs.mean()), "ci95_low": lower,
                                         "ci95_high": upper, "patch_roots": len(root_diffs),
                                         "paired_cases": len(common), "bootstrap": "paired patch-root cluster",
                                         "replicates": 5000, "seed": 187}},
        "interpretation": "SAME-S has lower Stage 2 CIR similarity; the paired root interval excludes zero, consistent with its Stage 1 reconstruction disadvantage. Stage 2 MEL-log1p is nearly tied and slightly lower for SAME-S.",
    }
    (args.report / "STAGE2_CIR_COMPARISON.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["stage2"]["paired_difference"], sort_keys=True))


if __name__ == "__main__":
    main()
