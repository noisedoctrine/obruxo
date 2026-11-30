"""Summarize the pilot on common native renders and retain paired comparisons."""

from collections import Counter
from itertools import combinations

import matplotlib
import numpy as np

from obruxo_training.audit import write_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


ENCODER_LABELS = {"cir_ast": "CIR", "clap_music": "CLAP", "vital_jepa_v7": "Vital JEPA V7"}
ENCODER_COLORS = {"cir_ast": "#005ea8", "clap_music": "#bd5000", "vital_jepa_v7": "#087659"}
HEAD_MARKERS = {"MLP": "o", "Transformer": "s", "Conformer": "^"}
METRICS = ("mrstft", "gain_matched_mrstft")


def arm_label(arm, labels=None):
    encoder, head = arm.split("-")
    return f"{(labels or ENCODER_LABELS)[encoder]} + {head}"


def plot_transfer_comparison(out, summaries, *, filename="changed-midi-comparison.png", labels=None, colors=None):
    labels = labels or ENCODER_LABELS
    colors = colors or ENCODER_COLORS
    original, matched = (summaries["transfer"][metric] for metric in METRICS)
    points = {arm: (value, matched[arm]) for arm, value in original.items()
              if arm != "template" and value is not None and matched[arm] is not None}
    if not points:
        return False
    mel = summaries["transfer"].get("mel_log1p")
    if mel is not None and any(mel.get(arm) is None for arm in points):
        raise ValueError("MEL-log1p is missing for a plotted arm")
    if mel is not None:
        lo, hi = min(mel[arm] for arm in points), max(mel[arm] for arm in points)

    def marker_area(value):
        return 70 + 250 * (value - lo) / (hi - lo) if hi > lo else 180

    fig, (ax, legend_ax) = plt.subplots(1, 2, figsize=(10.2, 5.8), gridspec_kw={"width_ratios": [4.5, 1.5]},
                                        layout="constrained")
    legend_ax.set_axis_off()
    ax.set_title("Reconstruction on changed MIDI", loc="left", fontweight="bold", pad=12)
    ax.set_xlabel("Original-level MR-STFT ↓")
    ax.set_ylabel("Gain-matched MR-STFT ↓")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e3eaee", linewidth=.8)
    for arm, xy in points.items():
        encoder, head = arm.split("-")
        size = marker_area(mel[arm]) if mel is not None else 86
        ax.scatter(*xy, color=colors[encoder], marker=HEAD_MARKERS[head], s=size,
                   edgecolors="white", linewidth=.8, alpha=.9, zorder=3)
    encoder_key = [Line2D([], [], linestyle="none", marker="o", markersize=7, color=colors[encoder], label=label)
                   for encoder, label in labels.items()]
    head_key = [Line2D([], [], linestyle="none", marker=marker, markersize=7, color="#384650", label=head)
                for head, marker in HEAD_MARKERS.items()]
    encoder_legend = legend_ax.legend(handles=encoder_key, title="Encoder", loc="upper left", bbox_to_anchor=(0, 1),
                                      frameon=False)
    legend_ax.add_artist(encoder_legend)
    head_legend_y = .60 if len(labels) <= 5 else .45
    head_legend = legend_ax.legend(handles=head_key, title="Head", loc="upper left", bbox_to_anchor=(0, head_legend_y), frameon=False)
    if mel is not None:
        legend_ax.add_artist(head_legend)
        keys = [ax.scatter([], [], s=marker_area(value), facecolor="#8999a3", edgecolor="white", alpha=.9)
                for value in (lo, (lo + hi) / 2, hi)]
        legend_ax.legend(keys, [f"{value:.4f}" for value in (lo, (lo + hi) / 2, hi)], title="MEL-log1p ↓",
                         loc="upper left", bbox_to_anchor=(0, .22 if len(labels) > 5 else .37), frameon=False,
                         scatterpoints=1, labelspacing=1.2)
    ax.margins(x=.075, y=.10)
    fig.savefig(out / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def paired_intervals(rows, scores):
    """Resample the same patch roots for every model and both MIDI roles."""
    rng = np.random.default_rng(174)
    roots = sorted({row["root"] for row in rows})
    indices = rng.integers(len(roots), size=(10_000, len(roots)))
    arms = tuple(scores)
    contrasts = {}
    for arm, baseline in combinations(arms, 2):
        delta = np.array([scores[arm][root] - scores[baseline][root] for root in roots])
        interval = np.quantile(delta[indices].mean(axis=1), (.025, .975))
        contrasts[f"{arm} minus {baseline}"] = {"mean": float(delta.mean()), "interval": interval.tolist()}
    return contrasts


def summarize(out, fits, cases, plan):
    arms = (*fits, "template")
    complete_roots = {row["root"] for row in cases} - {
        row["root"] for row in cases if any(score["status"] != "accepted" for score in row["scores"].values())}
    performance_counts = {role: len({row["midi"] for row in cases if row["role"] == role})
                          for role in ("reference", "transfer")}
    failures = {arm: dict(Counter(f"{row['role']}/{row['category']}" for row in cases
                                  if row["scores"][arm]["status"] != "accepted")) for arm in arms}
    diagnostics = ("rms_relative", "gain_db", "side_fraction_error", "envelope_mae")
    summaries, paired = {}, {}
    for role in ("reference", "transfer"):
        summaries[role], paired[role] = {}, {}
        rows = [row for row in cases if row["role"] == role and row["root"] in complete_roots]
        for metric in (*METRICS, *diagnostics):
            scores = {arm: {row["root"]: row["scores"][arm][metric] for row in rows} for arm in arms}
            summaries[role][metric] = {arm: float(np.mean(list(scores[arm].values()))) if rows else None for arm in arms}
            if metric in METRICS:
                paired[role][metric] = paired_intervals(rows, scores) if rows else {}
    qualified = [arm for arm in fits if complete_roots and not failures[arm] and all(
        paired[role]["mrstft"][f"{arm} minus template"]["interval"][1] < 0 for role in ("reference", "transfer"))]
    best = min(qualified, key=summaries["transfer"]["mrstft"].get) if qualified else None
    write_json(out / "summary.json", {"matched_roots": len(complete_roots), "performance_counts": performance_counts,
                                     "means": summaries, "paired": paired, "native_failures_by_group": failures,
                                     "qualified": qualified, "lowest_transfer_among_qualified": best})

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharex=True, sharey=True, layout="constrained")
    for enc, panel in zip(ENCODER_LABELS, axes, strict=True):
        panel.set_title(ENCODER_LABELS[enc])
        panel.set_xlabel("Optimizer updates")
        for arm, fit in fits.items():
            if arm.startswith(enc + "-"):
                panel.plot([point["update"] for point in fit["curve"]], [point["loss"] for point in fit["curve"]],
                           marker=".", label=arm.split("-")[-1])
        panel.grid(alpha=.25)
    axes[0].set_ylabel("Held-out parameter loss")
    axes[-1].legend()
    fig.savefig(out / "learning-curves.png", dpi=150)
    plt.close(fig)

    have_chart = plot_transfer_comparison(out, summaries)
    table = ["| Model | Reference ↓ | Changed MIDI ↓ | Changed MIDI, gain matched ↓ |", "| --- | ---: | ---: | ---: |"]
    for arm in (*sorted(qualified, key=summaries["transfer"]["mrstft"].get)[:2], "template"):
        label = "Fixed Vital template" if arm == "template" else arm_label(arm)
        scores = (summaries["reference"]["mrstft"][arm], *(summaries["transfer"][metric][arm] for metric in METRICS))
        table.append(f"| {label} | " + " | ".join(f"{score:.3f}" if score is not None else "—" for score in scores) + " |")
    lead = (f"{arm_label(best)} had the lowest changed-MIDI error among the arms that improved on the template on both performances. "
            "The paired arm comparisons in the results quantify the uncertainty in model selection."
            if best else "The pilot did not establish an arm that improves on the fixed template on both performances. Review the misses before scaling.")
    chart = ["![Mean original-level versus gain-matched error on changed MIDI](changed-midi-comparison.png)", "",
             "Each point shows the mean for one model. Lower values on both axes are better.",
             ""] if have_chart else []
    report = ["# Issue 174 · Frozen audio encoder pilot", "", lead, "",
              "Lower multiresolution STFT error (MR-STFT) means the native Vital render more closely matches the target spectrum over time. "
              "Each audio-only patch prediction is rendered on the reference MIDI and again on changed MIDI.", "", *table, "",
              f"Matched coverage was {len(complete_roots)}/{len(plan['dev'])} patch roots. "
              f"The assigned panel used {performance_counts['reference']} distinct reference and "
              f"{performance_counts['transfer']} distinct transfer performances.", "",
              *chart,
              "Paired 95% intervals resample patch roots and are conditional on this MIDI bank and training seed. "
              "Per-case scores, native failures by group, per-arm timing and parameter accuracy are in `cases.json`, `summary.json` and `fits.json`.", "",
              "## Execution and reproducibility", "",
              f"Training used {len(plan['train'])} recordings from {len(plan['train']) // 2} independent authored roots "
              f"and {plan['train_midi']} distinct performances. The shared patch scope is nine regressed controls and two "
              "hard categorical choices with five training logits. The exact codec, split, checkpoints and head sizes are pinned in `plan.json`.",
              "", "![Matched held-out learning curves](learning-curves.png)", ""]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
