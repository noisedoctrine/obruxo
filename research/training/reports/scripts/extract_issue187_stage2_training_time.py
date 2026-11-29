#!/usr/bin/env python
"""Extract Stage 2 metrics and training-only times from saved arm checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch


ARM_ORDER = (
    "Residual MLP + SAME-L", "Transformer + SAME-L",
    "Residual MLP + Stable Audio 3 Medium", "Transformer + Stable Audio 3 Medium",
    "Residual MLP + SAME-S", "Transformer + SAME-S",
    "Residual MLP + Stable Audio 3 Small Music", "Transformer + Stable Audio 3 Small Music",
)


def read_run(run_dir: Path, family: str) -> list[dict]:
    rows = []
    for arm_path in sorted(run_dir.glob("arm-*.json")):
        arm = json.loads(arm_path.read_text(encoding="utf-8"))
        mode, backbone = arm["mode"], arm["backbone"]
        adapter = "Residual MLP" if backbone == "residual_mlp" else "Transformer"
        trunk = ("SAME-L" if family == "medium" else "SAME-S") if mode == "latent" else (
            "Stable Audio 3 Medium" if family == "medium" else "Stable Audio 3 Small Music"
        )
        label = f"{adapter} + {trunk}"
        for key, report_metrics in arm.get("checkpoints", {}).items():
            update = int(key)
            checkpoint_path = run_dir / f"adapter-{mode}-{backbone}-{update}.pt"
            validation_path = run_dir / f"validation-{mode}-{backbone}-{update}.json"
            if not checkpoint_path.is_file() or not validation_path.is_file():
                raise FileNotFoundError(f"missing validated checkpoint evidence for {label} at {update}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if checkpoint.get("update") != update:
                raise ValueError(f"checkpoint update mismatch: {checkpoint_path}")
            metrics = checkpoint["report"]["checkpoints"][key]
            for metric in ("mel_log1p", "spectral_loss"):
                if not math.isclose(float(metrics[metric]), float(report_metrics[metric]), rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"saved checkpoint and arm report disagree on {metric}: {checkpoint_path}")
            validation = json.loads(validation_path.read_text(encoding="utf-8"))
            validation_metrics = validation["metrics"]
            for metric in ("mel_log1p", "spectral_loss"):
                if not math.isclose(float(metrics[metric]), float(validation_metrics[metric]), rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"checkpoint and validation record disagree on {metric}: {checkpoint_path}")
            rows.append({
                "arm": label,
                "family": family,
                "adapter": adapter,
                "downstream_model": trunk,
                "updates": update,
                "cumulative_training_seconds": float(checkpoint["train_seconds"]),
                "cumulative_training_hours": float(checkpoint["train_seconds"]) / 3600,
                "mel_log1p": float(metrics["mel_log1p"]),
                "spectral_loss_185": float(metrics["spectral_loss"]),
                "validation_clips": int(validation_metrics["clips"]),
                "checkpoint_file": checkpoint_path.name,
                "checkpoint_codec_revision": checkpoint["codec_revision"],
                "run_directory": run_dir.name,
                "selected_within_common_budget": False,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--medium-run", type=Path, required=True, help="Saved formal Medium/SAME-L run directory")
    parser.add_argument("--small-run", type=Path, required=True, help="Saved formal Small/SAME-S run directory")
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    rows = read_run(args.medium_run, "medium") + read_run(args.small_run, "small")
    if len({r["arm"] for r in rows}) != 8:
        raise ValueError("expected all eight Stage 2 arms")
    first_training_checkpoint = {arm: min(r["cumulative_training_seconds"] for r in rows
                                          if r["arm"] == arm and r["updates"] > 0)
                                for arm in ARM_ORDER}
    common_budget = max(first_training_checkpoint.values())
    selected = {}
    for arm in ARM_ORDER:
        eligible = [r for r in rows if r["arm"] == arm and r["cumulative_training_seconds"] <= common_budget]
        if not eligible:
            raise ValueError(f"no checkpoint for {arm} within the common measured-time budget")
        point = max(eligible, key=lambda r: (r["cumulative_training_seconds"], r["updates"]))
        point["selected_within_common_budget"] = True
        point["common_training_time_budget_seconds"] = common_budget
        selected[arm] = point

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["arm", "family", "adapter", "downstream_model", "updates", "cumulative_training_seconds",
              "cumulative_training_hours", "mel_log1p", "spectral_loss_185", "validation_clips",
              "checkpoint_file", "checkpoint_codec_revision", "run_directory", "selected_within_common_budget",
              "common_training_time_budget_seconds"]
    with args.output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (ARM_ORDER.index(r["arm"]), r["updates"])))
    print(json.dumps({"validated_checkpoint_rows": len(rows), "arms": len(selected),
                      "common_training_time_budget_seconds": common_budget,
                      "selected": {arm: {key: point[key] for key in (
                          "updates", "cumulative_training_seconds", "mel_log1p", "spectral_loss_185")}
                                   for arm, point in selected.items()},
                      "csv": str(args.output_csv)}, indent=2))


if __name__ == "__main__":
    main()
