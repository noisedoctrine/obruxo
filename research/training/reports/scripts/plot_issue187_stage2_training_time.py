#!/usr/bin/env python
"""Plot the checkpoint timing and metric CSV produced by the Stage 2 extractor."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ARM_COLORS = {
    "Residual MLP + SAME-L": "#1769aa",
    "Transformer + SAME-L": "#7b2cbf",
    "Residual MLP + Stable Audio 3 Medium": "#d1495b",
    "Transformer + Stable Audio 3 Medium": "#ed8b00",
    "Residual MLP + SAME-S": "#087f5b",
    "Transformer + SAME-S": "#20a4a1",
    "Residual MLP + Stable Audio 3 Small Music": "#6c757d",
    "Transformer + Stable Audio 3 Small Music": "#b56576",
}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("updates", "cumulative_training_seconds", "cumulative_training_hours", "mel_log1p", "spectral_loss_185"):
            row[key] = float(row[key])
        row["selected_within_common_budget"] = row["selected_within_common_budget"].lower() == "true"
        row["common_training_time_budget_seconds"] = float(row["common_training_time_budget_seconds"] or 0)
    return rows


def save_svg(fig, destination: Path) -> None:
    fig.savefig(destination, format="svg", bbox_inches="tight")
    lines = destination.read_text(encoding="utf-8").splitlines()
    destination.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def time_chart(rows: list[dict], metric: str, title: str, destination: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 7.2), layout="constrained")
    for label, color in ARM_COLORS.items():
        points = sorted((r for r in rows if r["arm"] == label), key=lambda r: r["updates"])
        if not points:
            continue
        focus = "SAME-S" in label
        ax.plot([r["cumulative_training_hours"] for r in points], [r[metric] for r in points],
                marker="o", markersize=4.2 if focus else 3.2,
                linewidth=2.8 if focus else 1.35, alpha=1.0 if focus else 0.78,
                color=color, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Cumulative optimizer training time (hours; validation excluded)")
    ax.set_ylabel(f"{title} (log scale; lower is better)")
    ax.set_title(f"Stage 2 · {title} vs training time")
    ax.grid(True, which="both", alpha=0.24)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, frameon=False)
    save_svg(fig, destination)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = read_rows(args.csv)
    selected = {row["arm"]: row for row in rows if row["selected_within_common_budget"]}
    if set(selected) != set(ARM_COLORS):
        raise ValueError("CSV must identify one common-budget checkpoint for each of the eight arms")
    budget = next(iter(selected.values()))["common_training_time_budget_seconds"]
    time_chart(rows, "mel_log1p", "MEL-log1p", args.output_dir / "STAGE2_MEL_VS_TRAINING_TIME.svg")
    time_chart(rows, "spectral_loss_185", "#185 spectral loss", args.output_dir / "STAGE2_SPECTRAL_VS_TRAINING_TIME.svg")

    fig, ax = plt.subplots(figsize=(11, 7.4), layout="constrained")
    offsets = [(7, 5), (7, -13), (7, 5), (7, -13), (7, 5), (7, -13), (7, 5), (7, -13)]
    for (label, point), offset in zip(selected.items(), offsets, strict=True):
        focus = "SAME-S" in label
        ax.scatter(point["mel_log1p"], point["spectral_loss_185"], s=100 if focus else 60,
                   color=ARM_COLORS[label], edgecolor="black" if focus else "white", linewidth=0.8,
                   label=label, zorder=3)
        short = label.replace("Residual MLP + ", "MLP + ").replace("Transformer + ", "Trf + ")
        ax.annotate(short, (point["mel_log1p"], point["spectral_loss_185"]), xytext=offset,
                    textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("MEL-log1p (log scale; lower is better)")
    ax.set_ylabel("#185 spectral loss (log scale; lower is better)")
    ax.set_title(f"Latest validated checkpoint per arm within {budget / 3600:.2f} h measured training")
    ax.grid(True, which="both", alpha=0.24)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, frameon=False)
    save_svg(fig, args.output_dir / "STAGE2_MEL_VS_SPECTRAL_COMMON_TIME.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
