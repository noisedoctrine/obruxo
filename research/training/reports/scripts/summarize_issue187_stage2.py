"""Build a frozen, matched-checkpoint summary of Issue 187 Stage 2."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ARMS = {
    "latent-residual_mlp": "Residual MLP + SAME-L",
    "latent-transformer": "Transformer + SAME-L",
    "generator-residual_mlp": "Residual MLP + Stable Audio 3 Medium",
    "generator-transformer": "Transformer + Stable Audio 3 Medium",
    "small-latent-residual_mlp": "Residual MLP + SAME-S",
    "small-latent-transformer": "Transformer + SAME-S",
    "small-generator-residual_mlp": "Residual MLP + Stable Audio 3 Small Music",
    "small-generator-transformer": "Transformer + Stable Audio 3 Small Music",
}
METRICS = ("mel_log1p", "spectral_loss", "ccpc", "si_sdr_db", "stft_log1p", "mrstft", "forward_seconds", "peak_xpu_bytes")
PATHS = {
    "medium": ("latent-residual_mlp", "latent-transformer", "generator-residual_mlp", "generator-transformer"),
    "small": ("latent-residual_mlp", "latent-transformer", "generator-residual_mlp", "generator-transformer"),
}


def load_runs(medium, small):
    rows = []
    for family, directory in (("medium", medium), ("small", small)):
        for mode in PATHS[family]:
            name = f"{family}-{mode}" if family == "small" else mode
            report = json.loads((directory / f"arm-{mode}.json").read_text(encoding="utf-8"))
            for step in sorted(report["checkpoints"], key=int):
                validation_path = directory / f"validation-{mode}-{step}.json"
                validation = json.loads(validation_path.read_text(encoding="utf-8"))
                cases = validation["cases"]
                checkpoint = report["checkpoints"][step]
                for case in cases:
                    rows.append({"family": family, "arm": name, "label": ARMS[name], "step": int(step),
                                 "root": case["state_id"], "midi_id": case["midi_id"], "pair_id": case["pair_id"],
                                 "role": case["clip_role"],
                                 **{metric: checkpoint.get(metric) if metric in ("forward_seconds", "peak_xpu_bytes")
                                    else case.get(metric) for metric in METRICS}})
    return rows


def summaries(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["family"], row["arm"], row["step"]), []).append(row)
    output = []
    for (family, arm, step), cases in sorted(groups.items(), key=lambda item: (item[0][0], item[0][2], item[0][1])):
        row = {"family": family, "arm": arm, "configuration": ARMS[arm], "updates": step,
               "clips": len(cases), "patch_roots": len({case["root"] for case in cases}),
               "midi_performances": len({case["midi_id"] for case in cases})}
        for metric in METRICS:
            values = [case[metric] for case in cases if case[metric] is not None]
            row[metric] = float(np.mean(values)) if values else None
        output.append(row)
    return output


def paired_intervals(rows, replicates=5000, seed=187):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["step"], row["arm"], row["root"]), {})[(row["pair_id"], row["role"])] = row
    arms_at_step = {step: set() for step, _, _ in grouped}
    for step, arm, _ in grouped:
        arms_at_step[step].add(arm)
    rng = np.random.default_rng(seed)
    results = []
    arms = sorted({row["arm"] for row in rows})
    metrics = ("mel_log1p", "spectral_loss", "ccpc")
    for step in sorted(arms_at_step):
        present = [arm for arm in arms if arm in arms_at_step[step]]
        roots = sorted({row["root"] for row in rows if row["step"] == step})
        for left_index, left in enumerate(present):
            for right in present[left_index + 1:]:
                root_diffs = {metric: [] for metric in metrics}
                matched = True
                for root in roots:
                    left_cases = grouped[(step, left, root)]
                    right_cases = grouped[(step, right, root)]
                    common = sorted(left_cases.keys() & right_cases.keys())
                    if not common:
                        matched = False
                        break
                    for metric in metrics:
                        if any(left_cases[key][metric] is None or right_cases[key][metric] is None for key in common):
                            matched = False
                            break
                        root_diffs[metric].append(float(np.mean([
                            left_cases[key][metric] - right_cases[key][metric] for key in common])))
                    if not matched:
                        break
                if not matched:
                    continue
                draws = rng.integers(0, len(roots), size=(replicates, len(roots)))
                for metric, values in root_diffs.items():
                    values = np.asarray(values)
                    boot = values[draws].mean(axis=1)
                    results.append({"updates": step, "left": left, "right": right, "contrast": "left minus right",
                                    "metric": metric, "mean_difference": float(values.mean()),
                                    "ci95_low": float(np.quantile(boot, .025)),
                                    "ci95_high": float(np.quantile(boot, .975)), "patch_roots": len(roots),
                                    "replicates": replicates, "seed": seed})
    return results


def write_csv(path, records):
    columns = list(records[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def plot_curves(path, rows):
    colors = {"latent": "#1f5a94", "generator": "#b44724"}
    styles = {"residual_mlp": "-", "transformer": "--"}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for axis, family, title in zip(axes, ("medium", "small"), ("Medium + SAME-L", "Small Music + SAME-S")):
        family_arms = sorted({row["arm"] for row in rows if row["family"] == family})
        for arm in family_arms:
            values = sorted((row for row in rows if row["arm"] == arm), key=lambda row: row["updates"])
            path_name, backbone = arm.split("-", 1) if family == "medium" else arm.removeprefix("small-").split("-", 1)
            axis.plot([row["updates"] for row in values], [row["mel_log1p"] for row in values],
                      color=colors[path_name], linestyle=styles[backbone], marker="o", markersize=3,
                      linewidth=1.6, label=ARMS[arm])
        axis.set_title(title)
        axis.set_xlabel("Optimizer updates")
        axis.set_yscale("log")
        axis.grid(True, which="both", color="#d9dee5", linewidth=.7)
        axis.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("Validation MEL-log1p (lower is better, log scale)")
    figure.suptitle("Stage 2 held-out audio reconstruction by saved checkpoint", y=1.02)
    figure.tight_layout()
    figure.savefig(path, format="svg", bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--medium", type=Path, required=True)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_runs(args.medium, args.small)
    summary = summaries(rows)
    intervals = paired_intervals(rows)
    write_csv(args.output / "STAGE2_CHECKPOINTS.csv", summary)
    write_csv(args.output / "STAGE2_PAIRED_INTERVALS.csv", intervals)
    plot_curves(args.output / "STAGE2_MEL_CURVES.svg", summary)
    (args.output / "STAGE2_CASE_METRICS.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
    payload = {"scope": {"validation_clips_per_checkpoint": 256, "patch_roots": 64, "midi_performances": 16,
                          "primary_metric": "mel_log1p", "bootstrap": "paired patch-root cluster bootstrap",
                          "replicates": 5000, "seed": 187},
               "summary": summary, "paired_intervals": intervals}
    (args.output / "STAGE2_SUMMARY.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(summary)} arm-checkpoints, {len(intervals)} paired intervals, and {len(rows)} clip records to {args.output}")


if __name__ == "__main__":
    main()
