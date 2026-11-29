"""Verify and summarize the matched 64-case Stage 3 architecture experiment."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_issue187_architecture import ARMS, BASE, EX, LABELS, DIRECT, latent
from run_surrogate_model_selection import _bootstrap_interval


METRICS = ("mel_log1p", "shared_spectral_loss")
TIME = "wall_seconds"
STEM = "STAGE3_ARCHITECTURE_64"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(run, rows, manifest):
    if len(rows) != 64 or len({row["case_id"] for row in rows}) != 64 or sum(row["pilot"] for row in rows) != 16:
        raise ValueError("Expected 64 unique cases, including the 16 retained pilots")
    ledger = EX.receipts(run)
    required = 0
    for case, row in zip(manifest["cases"], rows, strict=True):
        case_id = row["case_id"]
        if (row["case_sha256"] != BASE.canonical_sha256(case) or case_id != case["case_id"] or set(row["arms"]) != set(ARMS)):
            raise ValueError(f"Missing arm or changed recipe: {case_id}")
        rendered_roles = tuple(name for name in ARMS if name not in (DIRECT, latent.ARM)) if row["pilot"] else ("target", "initial", *ARMS)
        for name in rendered_roles:
            label = f"{case_id}:{name}"
            receipt = ledger[label]
            wave = np.load(run / "audio" / f"{case_id}-{name}.npy", allow_pickle=False)
            if (receipt["status"] != "accepted"
                    or {k: v for k, v in receipt["provenance"].items() if k != "request_id"} != manifest["renderer"]):
                raise ValueError(f"Invalid renderer receipt: {label}")
            EX.require_audio(wave, receipt, label)
            required += 1
        for arm in ARMS:
            fit = row["arms"][arm]
            cost = fit["optimizer"]
            if ((cost["candidate_categories"], cost["refined_categories"], cost["steps"]) != (24, 6, 16)
                    or any(not np.isfinite(fit["native"][metric]) for metric in METRICS)
                    or fit["optimization_wall_seconds"] <= 0):
                raise ValueError(f"Invalid optimization record: {case_id}:{arm}")
    if set(ledger) != {f"{row['case_id']}:{name}" for row in rows for name in (
            tuple(n for n in ARMS if n not in (DIRECT, latent.ARM)) if row["pilot"] else ("target", "initial", *ARMS))}:
        raise ValueError("Render ledger differs from the requested missing outcomes and shared inputs")
    return required


def flatten(rows):
    details = []
    for row in rows:
        minima = {m: min(row["arms"][arm]["native"][m] for arm in ARMS) for m in METRICS}
        for arm in ARMS:
            result = row["arms"][arm]
            search = result["optimization_wall_seconds"]
            total = result.get("encode_and_optimize_wall_seconds", search)
            item = {k: row[k] for k in ("case_id", "root", "midi_id", "midi_style", "pilot")}
            item.update(arm=arm, label=LABELS[arm], optimization_wall_seconds=search,
                        target_encoding_seconds=total - search, wall_seconds=total)
            for key in METRICS:
                item[f"initial_{key}"] = row["initial"][key]
                item[key] = result["native"][key]
                item[f"improvement_{key}"] = item[f"initial_{key}"] - item[key]
                item[f"best_{key}"] = int(item[key] == minima[key])
            details.append(item)
    return details


def describe(rows, details):
    summary = {"arms": {}, "initial": {m: float(np.mean([row["initial"][m] for row in rows])) for m in METRICS}}
    paired = []
    data = {arm: [item for item in details if item["arm"] == arm] for arm in ARMS}
    for arm in ARMS:
        group = data[arm]
        summary["arms"][arm] = arm_summary = {}
        wall = [item[TIME] for item in group]
        arm_summary[TIME] = {"median": float(np.median(wall)), "mean": float(np.mean(wall)),
                             "iqr": np.quantile(wall, [.25, .75]).tolist(),
                             "median_search": float(np.median([item["optimization_wall_seconds"] for item in group])),
                             "median_encoding": float(np.median([item["target_encoding_seconds"] for item in group]))}
        for m in METRICS:
            values = [item[m] for item in group]
            gains = [item[f"improvement_{m}"] for item in group]
            arm_summary[m] = {"mean": float(np.mean(values)), "median": float(np.median(values)),
                              "interval": _bootstrap_interval(rows, values), "mean_improvement": float(np.mean(gains)),
                              "improved": sum(gain > 0 for gain in gains), "best": sum(item[f"best_{m}"] for item in group)}
        arm_summary["added_48"] = {key: float(np.mean([item[key] for item in group if not item["pilot"]])) for key in METRICS}
        arm_summary["pilot_16"] = {key: float(np.mean([item[key] for item in group if item["pilot"]])) for key in METRICS}
    for left, right in combinations(ARMS, 2):
        for metric in (*METRICS, TIME):
            delta = [a[metric] - b[metric] for a, b in zip(data[left], data[right], strict=True)]
            ci_low, ci_high = _bootstrap_interval(rows, delta)
            faster = ([a[metric] / b[metric] for a, b in zip(data[left], data[right], strict=True)] if metric == TIME else [])
            paired.append({"left": left, "right": right, "metric": metric, "mean_left_minus_right": float(np.mean(delta)),
                           "ci95_low": ci_low, "ci95_high": ci_high, "left_wins": sum(value < 0 for value in delta),
                           "right_wins": sum(value > 0 for value in delta), "ties": sum(value == 0 for value in delta),
                           "median_left_to_right_time_ratio": float(np.median(faster)) if faster else ""})
    return summary, paired


def plot(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), layout="constrained")
    fig.suptitle("Native Vital reconstruction versus optimization time", fontsize=16, fontweight="bold")
    styles = (("#222222", "o"), ("#1761aa", "s"), ("#1761aa", "^"), ("#ac4a1d", "s"), ("#ac4a1d", "^"))
    for axis, metric, title in zip(axes, METRICS, ("Native MEL-log1p", "Shared #185 spectral loss"), strict=True):
        for arm, (color, marker) in zip(ARMS, styles, strict=True):
            record = summary["arms"][arm]
            y = record[metric]["mean"]
            low, high = record[metric]["interval"]
            axis.errorbar(record[TIME]["median"], y, yerr=np.array([[max(0., y - low)], [max(0., high - y)]]),
                          fmt=marker, color=color, capsize=4, markersize=7, label=LABELS[arm])
        axis.set(title=title, xlabel="Median search + target encoding (s)", ylabel="Mean loss ↓")
        axis.grid(alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].legend(loc="best", fontsize=8, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = EX.read_json(args.run / "cases.json")
    manifest = EX.read_json(args.run / "manifest.json")
    render_count = verify(args.run, rows, manifest)
    details = flatten(rows)
    summary, paired = describe(rows, details)
    summary.update(cases=len(rows), pilot_cases=sum(row["pilot"] for row in rows), seed=manifest["seed"],
                   distinct_patch_roots=len({row["root"] for row in rows}), distinct_midi=len({row["midi_id"] for row in rows}),
                   fresh_native_renders=render_count, checkpoints=manifest["checkpoints"], paired=paired)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / f"{STEM}_CASES.csv", details)
    write_csv(args.output / f"{STEM}_PAIRED.csv", paired)
    BASE.write_json(args.output / f"{STEM}_SUMMARY.json", summary)
    plot(summary, args.output / f"{STEM}_ACCURACY_TIME.png")


if __name__ == "__main__":
    main()
