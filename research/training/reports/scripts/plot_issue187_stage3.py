"""Plot the signed acoustic response and its size relative to native Vital."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qualification", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = json.loads(args.qualification.read_text(encoding="utf-8"))["summary"]
    labels = {"512": "512-point STFT", "2048": "2,048-point STFT", "8192": "8,192-point STFT",
              "lr_envelope": "Left/right envelope", "side_envelope": "Side envelope"}
    features = summary["feature_changes"]
    rows = [features[key] for key in labels]
    ticks = list(range(len(rows)))
    fig, (direction, size) = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
    fig.suptitle("How closely does the surrogate track Vital control changes?", weight="bold")
    means = [row["mean_cosine"] for row in rows]
    limits = [row["crossed_cluster_interval"] for row in rows]
    direction.errorbar(means, ticks, xerr=[[mean - ci[0] for mean, ci in zip(means, limits, strict=True)],
                                          [ci[1] - mean for mean, ci in zip(means, limits, strict=True)]],
                       fmt="o", color="#17498b", capsize=4)
    direction.set(title="Direction of change", xlabel="Mean cosine and 95% interval", xlim=(-.1, 1.05))
    direction.axvline(0, color="#586879", linestyle="--", linewidth=1)
    size.scatter([row["median_response_ratio"] for row in rows], ticks, color="#176b60", zorder=3)
    size.set(title="Size of change", xlabel="Median surrogate / Vital response", xlim=(0, 1.05))
    size.axvline(1, color="#586879", linestyle="--", linewidth=1)
    direction.set_yticks(ticks, [f"{label}  (n={row['valid']})" for label, row in zip(labels.values(), rows, strict=True)])
    direction.invert_yaxis()
    for axis in (direction, size):
        axis.grid(axis="x", alpha=.23)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
