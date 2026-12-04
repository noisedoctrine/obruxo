"""Validate and summarize the matched LFO shape representations on both renderers."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

SEEDS = (193, 733)
NATIVE = tuple(f"{arm}:{seed}" for arm in ("grid", "code") for seed in SEEDS)
PAPER = tuple(f"{arm}:{seed}" for arm in ("time", "grid", "code") for seed in SEEDS)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap(records, seed=193):
    all_groups = np.asarray(records, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(all_groups), size=(4000, len(all_groups)))
    sampled = all_groups[draws].sum(axis=1)
    return np.quantile(sampled[:, 0] / sampled[:, 1], [.025, .975]).tolist()


def native_summary(rows, cohort):
    pairs = defaultdict(dict)
    for row in rows:
        if row["cohort"] == cohort and row["audible"]:
            key = row["id"], row["view"]
            pairs[key][row["arm"]] = row
    if not pairs:
        return None
    if any(set(records) != set(NATIVE) for records in pairs.values()):
        raise ValueError("The native comparisons did not score the same inputs")
    common = [records for records in pairs.values() if all(row["native_error"] is not None and
              row["grid_oracle"] is not None and row["code_oracle"] is not None for row in records.values())]
    if not common:
        return None
    total = sum(group[NATIVE[0]]["muted_error"] for group in common)
    metrics = {}
    for name, arm, key in [(name, name, "native_error") for name in NATIVE] + [
            ("true_grid", NATIVE[0], "grid_oracle"), ("true_code", NATIVE[0], "code_oracle")]:
        metrics[name] = {"recovery": 1 - sum(group[arm][key] for group in common) / total,
                         "mae": np.mean([group[arm]["curve_mae"] for group in common]) if key == "native_error" else None,
                         "accepted": sum(group[arm][key] is not None for group in pairs.values())}
        audible_records = [group[arm] for group in pairs.values()]
        penalty = sum(row[key] if row[key] is not None else max(.003, 2 * row["muted_error"])
                      for row in audible_records)
        metrics[name]["recovery_with_failures"] = 1 - penalty / sum(row["muted_error"] for row in audible_records)
    effects = {}
    for seed in SEEDS:
        groups = defaultdict(lambda: np.zeros(2))
        shortfalls = defaultdict(lambda: np.zeros(2))
        for pair in common:
            grid, code = pair[f"grid:{seed}"], pair[f"code:{seed}"]
            groups[grid["family"]] += [grid["native_error"] - code["native_error"], grid["muted_error"]]
            grid_gap = grid["native_error"] - grid["grid_oracle"]
            code_gap = code["native_error"] - code["code_oracle"]
            shortfalls[grid["family"]] += [code_gap - grid_gap, grid["muted_error"]]
        contributions = list(groups.values())
        gap_delta, muted_total = np.sum(list(shortfalls.values()), axis=0)
        effects[str(seed)] = {"difference": metrics[f"code:{seed}"]["recovery"] - metrics[f"grid:{seed}"]["recovery"],
                              "interval": bootstrap(contributions), "groups": len(contributions),
                              "gap_difference": float(gap_delta / muted_total), "gap_interval": bootstrap(list(shortfalls.values()))}
    return {"arms": metrics, "comparisons": effects,
            "roots": len({v[NATIVE[0]]["id"] for v in common}), "paired_views": len(common), "audible_views": len(pairs)}


def paper_paired(cases):
    mapped = {(row["arm"], row["clip"]): row for row in cases}
    effects = {}
    for seed in SEEDS:
        groups = defaultdict(lambda: np.zeros(2))
        shortfalls = defaultdict(lambda: np.zeros(2))
        for (arm, clip), row in mapped.items():
            if arm != f"code:{seed}":
                continue
            match = mapped[f"grid:{seed}", clip]
            if row["curve_id"] != match["curve_id"]:
                raise ValueError("DDSP heads scored different curve groups")
            groups[row["curve_id"]] += [row["pcc"] - match["pcc"], 1]
            code_gap = row["mae"] - mapped["code_oracle", clip]["mae"]
            grid_gap = match["mae"] - mapped["grid_oracle", clip]["mae"]
            shortfalls[row["curve_id"]] += [code_gap - grid_gap, 1]
        grouped = list(groups.values())
        sums = np.sum(grouped, axis=0)
        gap_delta, clip_count = np.sum(list(shortfalls.values()), axis=0)
        effects[str(seed)] = {"difference": float(sums[0] / sums[1]), "interval": bootstrap(grouped), "groups": len(groups),
                              "gap_difference": float(gap_delta / clip_count), "gap_interval": bootstrap(list(shortfalls.values()))}
    return effects

def scope(out, registry):
    doc = ["# Native Vital control scope", ""]
    template = [json.loads(row) for row in registry.read_text(encoding="utf-8").splitlines()]
    all_rows = []
    for arm, size in (("grid", 97), ("code", 193)):
        groups = defaultdict(lambda: [0, 0])
        for field in template:
            key = field["control_key"]
            label = key.split("_")[0]
            editable = label == "lfo" and key.endswith("_curve")
            group = "LFO shapes" if editable else {
                "lfo": "LFO playback, rate and phase", "osc": "Oscillators and wavetable state",
                "filter": "Filters", "env": "Envelopes", "envelope": "Envelopes", "modulation": "Modulation routes and maps",
                "random": "Random sources", "sample": "Sampler", "chorus": "Chorus", "compressor": "Compression",
                "delay": "Delay", "distortion": "Distortion", "eq": "EQ", "flanger": "Flanger", "phaser": "Phaser",
                "reverb": "Reverb"}.get(label, "Voice, performance and global settings")
            groups[group][0] += int(editable)
            groups[group][1] += 1
            all_rows.append({**field, "experiment_id": "issue193_lfo_representation_comparison",
                             "variant": arm, "scope_family": group, "status": "predicted" if editable else "fixed",
                             "changeable": editable, "fixed_reason": None if editable else "original patch or controlled known route",
                             "fixed_source": None if editable else "frozen preset and case manifest",
                             "fixed_value": None, "data_sha256": None,
                             "output_type": ("grid heights" if arm == "grid" else "atom logits, phases and gains") if editable else "fixed",
                             "head_outputs": size if editable else 0, "minimum": 0. if editable else field["minimum"],
                             "maximum": 1. if editable else field["maximum"],
                             "active_condition": "this is the selected known filter LFO" if editable else None,
                             "update_method": "AdamW" if editable else "fixed",
                             "training_signal": "97 original curve samples, MSE" if editable else "none",
                             "gradient_path": "head; straight-through code selection" if editable and arm == "code" else
                                              "head" if editable else "none"})
        doc.extend([f"## {arm.capitalize()}", "", "| Vital control family | Editable slots / inventoried |",
                    "|---|---:|"])
        doc.extend(f"| {group} {'✅' if on else '❌'} | {on} / {total} |"
                   for group, (on, total) in sorted(groups.items(), key=lambda x: (not x[1][0], x[0])))
        doc.extend(["", f"Each of the listed shape slots is eligible. The head emits {size} values for one selected "
                    "LFO per patch. The other shapes retain their source preset values.", ""])
    (out / "CONTROL_SCOPE.md").write_text("\n".join(doc), encoding="utf-8")
    (out / "controls.jsonl.gz").write_bytes(gzip.compress(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in all_rows).encode(), mtime=0))


def figure(out, traces):
    fig = Figure(figsize=(10, 4.1), layout="constrained")
    FigureCanvasAgg(fig)
    for panel, (domain, run) in zip(fig.subplots(1, 2), traces.items(), strict=True):
        for key, rows in run["trace"].items():
            arm, seed = key.split(":")
            x = [row["update"] for row in rows]
            y = [row["dev"] for row in rows]
            color = {"time": "C0", "grid": "C1", "code": "C2"}[arm]
            panel.plot(x, y, color=color, linestyle="-" if seed == "193" else "--", marker="o",
                       label=arm if seed == "193" else None)
            best = [i for i, row in enumerate(rows) if row["best"]][-1]
            panel.scatter(x[best], y[best], marker="*", s=100, color=color)
        panel.set(xlabel="Optimizer updates", ylabel="Development STFT loss" if domain == "ddsp" else "Development shape MSE")
        panel.legend(fontsize=8)
        panel.grid(alpha=.22)
    fig.savefig(out / "validation.png", dpi=160)


def report(out):
    result = read(out / "results.json")
    qualification = result["qualification"]
    timing = read(out / "training-timing.json")
    recovery = read(out / "recovery.json") if (out / "recovery.json").exists() else None
    traces = {domain: read(out / f"{domain}-curves.json") for domain in ("ddsp", "native")}
    if sum(timing.values()) > 10805 or not all(name in result["paper"] for name in PAPER):
        raise ValueError("Incomplete or over-budget model comparison")
    if any(any(not rows or not any(row["best"] for row in rows) for rows in value["trace"].values())
           for value in traces.values()):
        raise ValueError("Missing development checkpoint")
    native = {key: native_summary(result["native_cases"], key) for key in ("controlled", "untouched")}
    ddsp = result["paper"]
    ddsp_effects = paper_paired(result["ddsp_cases"])
    main = native["controlled"]
    if not main:
        raise ValueError("No common audibly routed native scoring views")
    effects = main["comparisons"]
    headline = " and ".join(f"{100 * effects[str(seed)]['difference']:+.1f} points (seed {seed})" for seed in SEEDS)
    best_native_recovery = max(main["arms"][name]["recovery"] for name in NATIVE)
    paper_pcc = ddsp["published_reproduction"]["pcc"]
    thanks = ["# Editable LFO shape comparison", "",
              f"On **{main['roots']} held-out controlled Vital patches**, the codebook changed recovered modulation "
              f"by **{headline}** versus the direct grid. The best learned run recovered **{best_native_recovery:.1%}** "
              "of the error caused by muting the LFO, and both heads estimated one known filter LFO. The earlier "
              f"DDSP checkpoint scored filter correlation **{paper_pcc:.3f}** under the reused evaluator.", "",
              "## Native Vital", "",
              "The recovery percentage is the fraction of changed-MIDI stereo MEL error removed relative to muting "
              "only the known filter route. The oracle rows store a supplied true shape. A prediction gap compares each model with the true shape encoded in its own representation. "
              "All predictions use the same untouched audio input and the same MIDI, LFO rate, phase and route depth.", "",
              "| Arm | Paired recovery ↑ | Gap to own oracle ↓ | Recovery with failures ↑ | Curve MAE ↓ | Accepted renders |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, row in main["arms"].items():
        mae = "—" if row["mae"] is None else f"{row['mae']:.4f}"
        kind = key.split(":")[0]
        oracle = main["arms"].get(f"true_{kind}")
        gap = f"{100 * (oracle['recovery'] - row['recovery']):.1f} pp" if oracle else "—"
        thanks.append(f"| {key} | {row['recovery']:.1%} | {gap} | {row['recovery_with_failures']:.1%} | {mae} | "
                      f"{row['accepted']} / {main['audible_views']} |")
    audit_path = out / "native-validation-audit.json"
    if audit_path.exists():
        audit = read(audit_path)
        best = min(row["saved_dev"] for row in audit["heads"].values())
        thanks.extend(["", f"A predictor that always returned the mean training curve scored "
                       f"**{audit['train_mean_dev_mse']:.4f} validation MSE** across 14 presets. "
                       f"The lowest MSE among the four saved heads was **{best:.4f}**. "
                       "All four runs ended with lower training error and higher validation error than at initialization. "
                       "The first checkpoint eligible for selection came at update 80. "
                       "[Training and validation from initialization](native-validation-audit.png) · "
                       "[Replay measurements](native-validation-audit.json)"])
    thanks.extend(["", f"The primary comparison uses {main['paired_views']} matched audible transfer views. "
                   "That panel requires both oracles and all four predictions to render successfully. The all-view sensitivity column uses "
                   "the same failure penalty as PR #194, max(0.003, twice the matched muted error).", ""])
    for seed, effect in effects.items():
        lo, hi = effect["interval"]
        gap_lo, gap_hi = effect["gap_interval"]
        thanks.append(f"- Codebook minus grid, seed {seed}. {100 * effect['difference']:+.1f} points, with paired "
                      f"95% preset-family interval [{100 * lo:+.1f}, {100 * hi:+.1f}]. The difference in gaps to the "
                      f"respective oracles was {100 * effect['gap_difference']:+.1f} points "
                      f"[{100 * gap_lo:+.1f}, {100 * gap_hi:+.1f}].")
    if all(effect["interval"][0] <= 0 <= effect["interval"][1] for effect in effects.values()):
        thanks.extend(["", "The Vital audio comparison is inconclusive between the two heads. The grid remains the "
                       "baseline for testing a better predictor because it preserves more of the supplied modulation "
                       "and avoids introducing another approximation. The codebook's smaller oracle gap can also "
                       "reflect its lower starting reference."])
    if native["untouched"]:
        own = native["untouched"]
        lines = ", ".join(f"{key} {row['recovery']:.1%}" for key, row in own["arms"].items())
        thanks.extend(["", f"The untouched PR #194 retest has {own['roots']} presets and {own['paired_views']} matched "
                       f"audible transfer views. {lines}. This is an exploratory transfer check."])
    thanks.extend(["", "## DDSP on the original held-out curves", "",
                   "| Arm | Filter correlation ↑ | Curve MAE ↓ | MAE above own oracle ↓ | Multi-resolution STFT loss ↓ |",
                   "|---|---:|---:|---:|---:|"])
    for name, numbers in ddsp.items():
        kind, separator, _ = name.partition(":")
        oracle = ddsp.get(f"{kind}_oracle") if separator else None
        gap = f"{numbers['mae'] - oracle['mae']:.4f}" if oracle else "—"
        thanks.append(f"| {name} | {numbers['pcc']:.3f} | {numbers['mae']:.4f} | {gap} | {numbers['mss']:.4f} |")
    thanks.append("")
    for seed, effect in ddsp_effects.items():
        lo, hi = effect["interval"]
        gap_lo, gap_hi = effect["gap_interval"]
        thanks.append(f"- Codebook minus grid correlation, seed {seed}. {effect['difference']:+.3f} "
                      f"with 95% target-curve-bootstrap interval [{lo:+.3f}, {hi:+.3f}]. The difference in MAE above "
                      f"the respective oracles was {effect['gap_difference']:+.4f} [{gap_lo:+.4f}, {gap_hi:+.4f}].")
    thanks.extend(["", "The 1,024 clips contain 52 distinct target curves. The original model is a frozen reference. "
                   "The three matched heads use cached features from that same checkpoint, with the wavetable and "
                   "amplitude outputs held at its predictions. All trainable DDSP heads use audio loss. The native "
                   "heads share the same 97 original curve targets and curve MSE. Hard code selection is used for inference. "
                   "The oracle gaps describe prediction at this training budget against one encoding of the supplied shape. "
                   "A data-efficiency comparison would require matched runs at several training set sizes.", "",
                   "## Dataset and reproducibility", "",
                   "| Native cohort | Preset roots | Input examples | Routed and audible test roots |",
                   "|---|---:|---:|---:|"])
    for key in ("train", "dev", "test", "untouched"):
        row = qualification[key]
        thanks.append(f"| {key} | {row['roots']} | {row['examples']} | {row['audible_roots'] if key != 'train' else '—'} |")
    thanks.extend(["", "The controlled settings add one LFO-to-filter route to held-out corpus backgrounds. The original "
                   "filter route is used in the untouched retest. Native feature conditioning includes the known playback "
                   "and route settings. The DDSP curves are evaluated on their original time axis.", "",
                   f"The shared training budget was charged **{sum(timing.values()) / 60:.1f} minutes**.", ""])
    if recovery:
        thanks.extend([f"Windows standby interrupted the DDSP runs. Scoring uses the saved best development states. The "
                       f"budget charges a conservative {recovery['charged_ddsp_seconds'] / 60:.1f}-minute upper bound "
                       "for DDSP training from the power-event timestamps. Native training resumed with a clock that "
                       "excludes standby time. [Interruption and budget receipt](recovery.json)", ""])
    thanks.extend(["Stars mark the development-selected checkpoint for each arm and seed. Solid and dashed lines "
                   "distinguish the two seeds.", "",
                   "![Matched validation curves](validation.png)", "",
                   "[Per-clip measurements](results.json) · [Control scope](CONTROL_SCOPE.md) · "
                   "[Machine-readable controls](controls.jsonl.gz)", ""])
    (out / "REPORT.md").write_text("\n".join(thanks), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"native": native, "paper": ddsp, "paper_paired": ddsp_effects,
                                                   "training": timing, "recovery": recovery}, indent=2),
                                      encoding="utf-8")
    figure(out, traces)
    scope(out, Path(__file__).resolve().parents[3] / "modelling/control_scope/stage_a_controls.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    report(parser.parse_args().output)
