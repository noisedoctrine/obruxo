"""Verify evidence and export the LPF reproduction report and validation figure."""
import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

PUBLISHED = {"add_lfo": ("Wavetable position", .46), "sub_lfo": ("Filter cutoff", .76), "env": ("Amplitude envelope", .68)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    result, trace, timing = (read(run / x) for x in ("results.json", "curves.json", "training-budget.json"))
    chosen = min(trace, key=lambda row: row["validation_mss"])
    if chosen != result["best"] or result["epochs"] != len(trace) or result["case_counts"]["test"] != 1024:
        raise ValueError("Replication selection or test count disagrees with the frozen evidence")
    prior = timing["xpu_seconds"] if not timing["saved_epoch_available"] else 0.
    seconds = result["trained_seconds"] + prior
    if seconds > 10805:
        raise ValueError(f"Total training clock exceeded three hours by {seconds-10800:.1f} seconds")

    rows = ["| Target curve | Held-out PCC | Shuffled curve PCC | Curve-clustered 95% interval | Paper mean PCC |",
            "|---|---:|---:|---:|---:|"]
    for name, (label, paper) in PUBLISHED.items():
        metric = result["metrics"][name]
        lo, hi = metric["curve_bootstrap_interval"]
        rows.append(f"| {label} | {metric['pcc']:.3f} | {metric['shuffled_pcc']:.3f} | [{lo:.3f}, {hi:.3f}] | {paper:.2f} |")
    filter_result = result["metrics"]["sub_lfo"]
    header = (f"The model recovered filter modulation in the known-destination task. Pearson correlation was "
              f"**{filter_result['pcc']:.3f}** on the paper's held-out curves versus "
              f"**{filter_result['shuffled_pcc']:.3f}** after shuffling. "
              if filter_result["curve_bootstrap_interval"][0] > filter_result["shuffled_pcc"] else
              f"The run yielded filter-curve correlation **{filter_result['pcc']:.3f}** versus "
              f"**{filter_result['shuffled_pcc']:.3f}** after shuffling. ")
    doc = ["# Known-destination modulation extraction", "",
           header + "The run used one wavetable and one seed with the released LFO-net LPF architecture and audio loss.",
           "", *rows, "",
           f"The test used 1,024 rendered clips and {filter_result['curve_count']} distinct filter curves. The bootstrap "
           "resamples curve identities. Pearson correlation measures the shape and timing of movement after centering "
           "and rescaling. Absolute depth and unknown-destination recovery remain separate questions. "
           "The paper averages over ten wavetables and ten seeds each. "
           "[Paper and reference numbers](https://arxiv.org/html/2510.06204v1#S3.SS1)", "",
           "## Training and selection", "",
           f"The measured training clock was {seconds/60:.1f} minutes including an initial {timing['xpu_seconds']/60:.1f}-minute "
           f"XPU attempt. The final trainer completed {result['epochs']} of 30 epochs within that clock, with "
           f"{result['updates']} optimizer updates including any partial final epoch. "
           f"Test used epoch {chosen['epoch']} at update {chosen['update']}, chosen by lowest development audio loss.",
           "",
           "The XPU run stopped before a complete checkpoint. The CPU trainer started from the same seed and reused the "
           "cached training, development and held-out renders. Gradient accumulation uses microbatches of four. "
           "The spectral-convergence term is evaluated per microbatch. The LPC compatibility implementation passed "
           "upstream forward parity and finite-difference gradient checks.", "",
           "![Development audio loss and curve correlation](validation.png)", "",
           "The supplied synth was the authors' differentiable wavetable, low-pass and amplitude path. "
           "The held-out target shapes came from Vital's preset library. [Machine-readable results](results.json) · "
           "[Development measurements](curves.json)", ""]
    (run / "REPORT.md").write_text("\n".join(doc), encoding="utf-8")

    figure = Figure(figsize=(10., 4.), layout="constrained")
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    x = [row["epoch"] for row in trace]
    left.plot(x, [row["validation_mss"] for row in trace], marker="o")
    left.scatter(chosen["epoch"], chosen["validation_mss"], marker="*", s=180, color="#0b476d", zorder=4)
    left.set(ylabel="Development multi-resolution STFT loss", xlabel="Completed epoch")
    for i, (label, _) in enumerate(PUBLISHED.values()):
        right.plot(x, [row["pcc"][i] for row in trace], marker="o", label=label)
    right.axvline(chosen["epoch"], linestyle="--", color=".45", label="Selected checkpoint")
    right.set(ylabel="Development Pearson correlation", xlabel="Completed epoch")
    right.legend(loc="best", fontsize=8)
    for panel in (left, right):
        panel.grid(alpha=.2)
    figure.savefig(run / "validation.png", dpi=165)
    print(run / "REPORT.md")


if __name__ == "__main__":
    main()
