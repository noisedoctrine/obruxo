"""Summarize the targeted 3,000-update CIR and CLAP comparison."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


TRAINING = Path(__file__).resolve().parents[2]
REPOSITORY = Path(__file__).resolve().parents[4]
REPORT = TRAINING / "reports/issue187_pretrained_vital_surrogates"
CONFIGS = {
    "same-l-mlp-3000": "Residual MLP + SAME-L",
    "same-l-transformer-3000": "Transformer + SAME-L",
    "same-s-mlp-3000": "Residual MLP + SAME-S",
    "same-s-transformer-3000": "Transformer + SAME-S",
}
ADAPTER_CHECKPOINTS = {
    "same-l-mlp-3000": "tmp/issue187-formal/adapter-latent-residual_mlp-3000.pt",
    "same-l-transformer-3000": "tmp/issue187-formal/adapter-latent-transformer-3000.pt",
    "same-s-mlp-3000": "tmp/issue187-small-study/formal/adapter-latent-residual_mlp-3000.pt",
    "same-s-transformer-3000": "tmp/issue187-small-study/formal/adapter-latent-transformer-3000.pt",
}
STAGE1 = {"stage1-same-l": "Stage 1 true-latent reconstruction + SAME-L",
          "stage1-same-s": "Stage 1 true-latent reconstruction + SAME-S"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scores(directory, metric, name):
    path = directory / f"{metric}-{name}.json"
    scores = read_json(path)["cases"]
    values = {case: float(value) for case, value in scores.items() if value is not None}
    if len(values) != len(scores) or not all(np.isfinite(value) for value in values.values()):
        raise ValueError(f"{metric}/{name}: expected finite scores for all {len(scores)} cases")
    return values


def paired(left, right, metadata, *, metric, direction, replicates=5000, seed=187):
    cases = sorted(metadata)
    if set(left) != set(cases) or set(right) != set(cases):
        raise ValueError(f"{metric}: compared arms do not have exactly the same cases")
    root_diffs = {}
    for case in cases:
        root_diffs.setdefault(metadata[case]["root"], []).append(left[case] - right[case])
    roots = sorted(root_diffs)
    values = np.asarray([np.mean(root_diffs[root]) for root in roots], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(replicates, len(values)))
    boot = values[draws].mean(axis=1)
    return {"metric": metric, "contrast": "left minus right", "direction": direction,
            "mean_difference": float(values.mean()), "ci95_low": float(np.quantile(boot, .025)),
            "ci95_high": float(np.quantile(boot, .975)), "patch_roots": len(roots),
            "paired_cases": len(cases), "bootstrap": "paired patch-root cluster",
            "replicates": replicates, "seed": seed}


def invert(result, left, right):
    return {**result, "left": left, "right": right,
            "mean_difference": -result["mean_difference"],
            "ci95_low": -result["ci95_high"], "ci95_high": -result["ci95_low"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    args = parser.parse_args()

    stage2_rows = [json.loads(line) for line in (args.report_dir / "STAGE2_CASE_METRICS.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    checkpoint_means = {row["configuration"]: row for row in
                        read_json(args.report_dir / "STAGE2_SUMMARY.json")["summary"]
                        if row["updates"] == 3000}
    by_label = {label: {f"{row['pair_id']}-{row['role']}": row for row in stage2_rows
                        if row["label"] == label and row["step"] == 3000}
                for label in CONFIGS.values()}
    metadata = {label: {case: {"root": row["root"], "midi_id": row["midi_id"],
                              "pair_id": row["pair_id"], "clip_role": row["role"]}
                        for case, row in cases.items()} for label, cases in by_label.items()}

    metrics = {}
    stage2_means = {}
    case_rows = []
    for name, label in CONFIGS.items():
        case_set = set(metadata[label])
        cir = load_scores(args.scores_dir, "cir", name)
        clap = load_scores(args.scores_dir, "clap", name)
        if set(cir) != case_set or set(clap) != case_set:
            raise ValueError(f"{label}: score cases differ from the Stage 2 validation panel")
        metric_scores = {"cir_cosine": cir, "clap_cosine": clap}
        row_data = checkpoint_means[label]
        stage2_means[label] = {"mel_log1p": row_data["mel_log1p"], "valid_cases": len(case_set)}
        metrics[label] = {metric: {"mean": float(np.mean(list(values.values()))), "valid_cases": len(values),
                                  "total_cases": len(case_set)}
                          for metric, values in metric_scores.items()}
        for case in sorted(case_set):
            case_rows.append({**metadata[label][case], "configuration": label, "updates": 3000,
                              "mel_log1p": by_label[label][case]["mel_log1p"],
                              "cir_cosine": cir[case], "clap_cosine": clap[case],
                              "evaluation": "Stage 2 prediction"})

    stage1_meta = {}
    stage1_scores = {}
    for name, label in STAGE1.items():
        manifest = read_json(args.scores_dir / f"waveforms-{name}.json")
        stage1_meta[label] = {row["case"]: {"root": row["state_id"], "midi_id": row["midi_id"],
                                            "pair_id": row["pair_id"], "clip_role": row["clip_role"]}
                              for row in manifest}
        stage1_scores[label] = load_scores(args.scores_dir, "clap", name)
        if set(stage1_scores[label]) != set(stage1_meta[label]):
            raise ValueError(f"{label}: CLAP scores differ from the Stage 1 panel")
        case_rows.extend({**stage1_meta[label][case], "configuration": label, "updates": None,
                          "mel_log1p": None, "cir_cosine": None, "clap_cosine": stage1_scores[label][case],
                          "evaluation": "Stage 1 true-latent reconstruction"}
                         for case in sorted(stage1_meta[label]))

    comparisons = []
    pairs = (("same-s-mlp-3000", "same-l-mlp-3000", "codec; Residual MLP"),
             ("same-s-transformer-3000", "same-l-transformer-3000", "codec; Transformer"),
             ("same-l-transformer-3000", "same-l-mlp-3000", "adapter; SAME-L"),
             ("same-s-transformer-3000", "same-s-mlp-3000", "adapter; SAME-S"))
    label_for = CONFIGS
    for left_name, right_name, comparison in pairs:
        left, right = label_for[left_name], label_for[right_name]
        if metadata[left] != metadata[right]:
            raise ValueError(f"{comparison}: paired case metadata differs")
        for metric in ("cir_cosine", "clap_cosine"):
            left_scores = load_scores(args.scores_dir, metric.split("_")[0], left_name)
            right_scores = load_scores(args.scores_dir, metric.split("_")[0], right_name)
            result = paired(left_scores, right_scores, metadata[left], metric=metric,
                            direction="higher similarity is better")
            comparisons.append({"comparison": comparison, "left": left, "right": right, **result})

    stage1_left, stage1_right = list(STAGE1.values())
    if stage1_meta[stage1_left] != stage1_meta[stage1_right]:
        raise ValueError("Stage 1 SAME-L and SAME-S panels are not paired")
    comparisons.append({"comparison": "Stage 1 codec; true-latent CLAP context",
                        "left": stage1_left, "right": stage1_right,
                        **paired(stage1_scores[stage1_left], stage1_scores[stage1_right],
                                 stage1_meta[stage1_left], metric="clap_cosine",
                                 direction="higher similarity is better")})

    # Reuse the established Stage 2 bootstrap results for MEL rather than recomputing them.
    mel_rows = [row for row in csv.DictReader((args.report_dir / "STAGE2_PAIRED_INTERVALS.csv").open(
        encoding="utf-8")) if row["updates"] == "3000" and row["metric"] == "mel_log1p"]
    internal_pairs = (("latent-residual_mlp", "small-latent-residual_mlp", "codec; Residual MLP",
                       "Residual MLP + SAME-S", "Residual MLP + SAME-L"),
                      ("latent-transformer", "small-latent-transformer", "codec; Transformer",
                       "Transformer + SAME-S", "Transformer + SAME-L"),
                      ("latent-residual_mlp", "latent-transformer", "adapter; SAME-L",
                       "Transformer + SAME-L", "Residual MLP + SAME-L"),
                      ("small-latent-residual_mlp", "small-latent-transformer", "adapter; SAME-S",
                       "Transformer + SAME-S", "Residual MLP + SAME-S"))
    for left_arm, right_arm, comparison, output_left, output_right in internal_pairs:
        row = next(item for item in mel_rows if item["left"] == left_arm and item["right"] == right_arm)
        mel = invert({"metric": row["metric"], "contrast": row["contrast"],
                      "mean_difference": float(row["mean_difference"]),
                      "ci95_low": float(row["ci95_low"]), "ci95_high": float(row["ci95_high"])},
                     output_left, output_right)
        comparisons.append({"comparison": comparison, "left": output_left, "right": output_right,
                            "metric": row["metric"], "contrast": row["contrast"],
                            "direction": "lower error is better", "mean_difference": mel["mean_difference"],
                            "ci95_low": mel["ci95_low"], "ci95_high": mel["ci95_high"],
                            "patch_roots": int(row["patch_roots"]), "paired_cases": 256,
                            "bootstrap": "paired patch-root cluster", "replicates": int(row["replicates"]),
                            "seed": 187})

    cir_records = [read_json(args.scores_dir / f"cir-{name}.json") for name in CONFIGS]
    clap_records = [read_json(args.scores_dir / f"clap-{name}.json") for name in (*CONFIGS, *STAGE1)]
    cir_digests = {row["checkpoint_sha256"] for row in cir_records}
    clap_digests = {row["checkpoint_sha256"] for row in clap_records}
    if len(cir_digests) != 1 or len(clap_digests) != 1:
        raise ValueError("encoder checkpoint digests differ between configurations")

    args.report_dir.mkdir(parents=True, exist_ok=True)
    with (args.report_dir / "STAGE2_CIR_CLAP_3000_CASES.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("evaluation", "configuration", "updates", "root", "midi_id", "pair_id", "clip_role",
                  "mel_log1p", "cir_cosine", "clap_cosine")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(case_rows, key=lambda row: (row["evaluation"], row["configuration"],
                                                             row["root"], row["midi_id"], row["clip_role"])))

    result = {"research_question": "Do CIR and CLAP agree on relative acoustic similarity across SAME-L/SAME-S and MLP/Transformer at 3000 updates?",
              "panel": {"clips_per_stage2_arm": 256, "patch_roots": 64, "midi_performances": 16},
              "evaluation": {"similarity_direction": "higher cosine similarity is more similar",
                             "training_updates": 0, "vital_renders": 0,
                             "reference_embeddings_reused_within_each_encoder": True,
                             "paired_uncertainty": "paired patch-root cluster bootstrap",
                             "bootstrap_replicates": 5000, "bootstrap_seed": 187,
                             "runtime": {"python": "3.12.13", "numpy": "1.26.4", "scipy": "1.17.1",
                                         "torch": "2.12.1+xpu", "transformers": "4.50.0",
                                         "librosa": "1.0.0", "laion_clap": "1.1.7",
                                         "device": "cpu", "workers_per_encoder": 8,
                                         "torch_threads_per_worker": 1},
                             "preprocessing": {
                                 "CIR": "Existing locked adapter: mono mix, polyphase resample to 16 kHz, no gain normalization.",
                                 "CLAP": "Existing locked LAION-CLAP Music adapter: mono mix, polyphase resample to 48 kHz, no gain normalization."}},
              "stage2": {"updates": 3000,
                         "configurations": [{"configuration": label,
                                             "adapter_checkpoint_sha256": sha256(REPOSITORY / ADAPTER_CHECKPOINTS[name]),
                                             **stage2_means[label], **metrics[label]}
                                            for name, label in CONFIGS.items()],
                         "comparisons": comparisons},
              "stage1_true_latent_clap_context": [
                  {"configuration": label, "clap_cosine": {"mean": float(np.mean(list(values.values()))),
                                                               "valid_cases": len(values), "total_cases": len(values)},
                   "panel": {"patch_roots": 64, "midi_performances": 16}}
                  for label, values in stage1_scores.items()],
              "ranking_note": "Compare rank directions within a metric only. Absolute CIR and CLAP cosine scales are not comparable.",
              "provenance": {"stage2_waveforms": "saved 3000-update validation predictions",
                             "stage1_waveforms": "existing Stage 1 true-latent reconstruction waveforms",
                             "cir_checkpoint": {"id": "cir_ast", "sha256": next(iter(cir_digests))},
                             "clap_checkpoint": {"id": "clap_music", "sha256": next(iter(clap_digests))}}}
    (args.report_dir / "STAGE2_CIR_CLAP_3000.json").write_text(json.dumps(result, indent=2) + "\n",
                                                                 encoding="utf-8")
    print(json.dumps({"stage2_metrics": metrics, "stage1_clap": result["stage1_true_latent_clap_context"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
