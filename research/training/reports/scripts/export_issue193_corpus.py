"""Publish checked, metadata-only evidence for the completed corpus routing run."""
import argparse
from collections import defaultdict
from datetime import datetime
import gzip
import json
from pathlib import Path
import re

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

ARMS = {"edge": "One-pass edge scorer", "autoregressive": "Autoregressive Transformer",
        "editor": "Iterative graph editor", "render_editor": "Editor with Vital feedback",
        "flow": "Conditional graph flow"}
SIGNALS = {"edge": "edge presence BCE and signed depth MSE",
           "autoregressive": "edge/STOP cross-entropy and signed depth MSE",
           "editor": "repair corrupted graphs with edge presence BCE and signed depth MSE",
           "render_editor": "repair corrupted graphs conditioned on current Vital render features",
           "flow": "discrete edge replacement and continuous signed-depth flow matching"}
DEST = ["osc_1_level", "osc_1_pan", "osc_1_tune", "filter_1_cutoff", "filter_1_resonance"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(path, payload):
    path.write_bytes(gzip.compress(payload.encode("utf-8"), mtime=0))


def controls(directory, research):
    template = [json.loads(line) for line in
                (research / "modelling/control_scope/stage_a_controls.jsonl").read_text(encoding="utf-8").splitlines()]
    inventory, sections = [], []
    for arm, title in ARMS.items():
        groups = defaultdict(list)
        for old in template:
            key = old["control_key"]
            match = re.fullmatch(r"modulation_(\d+)_(source|destination|amount)", key)
            route = key.startswith("modulation")
            changeable = bool(match and int(match[1]) <= 6)
            family = ("Route connections and signed depths" if match else "Route flags and remaps") if route else old["family"]
            if not route:
                label = key.removeprefix("settings.").split("_", 1)[0]
                family = {"osc": "Oscillators", "sample": "Sampler", "filter": "Filters", "env": "Envelopes",
                          "lfo": "LFOs and native curves", "random": "Random sources", "envelope": "Envelopes"}.get(label)
                if family is None:
                    family = (label.title() if label in ("chorus", "compressor", "delay", "distortion",
                                                          "eq", "flanger", "phaser", "reverb")
                              else "Voice, performance, macros and global settings")
            row = {**old, "experiment_id": "issue193_corpus_routing", "variant": arm, "scope_family": family,
                   "changeable": changeable, "status": "predicted" if changeable else "disabled" if route else "fixed",
                   "fixed_value": None, "fixed_reason": None, "head_outputs": None if changeable else 0,
                   "update_method": "AdamW on routing head" if changeable else "none",
                   "fixed_source": None if changeable else "empty linear route template" if route else "source preset",
                   "training_signal": SIGNALS[arm] if changeable else "none",
                   "gradient_path": "through prediction head" if changeable else "none",
                   "active_condition": "occupied canonical route slot" if changeable else None,
                   "output_type": "shared edge head" if changeable else "fixed"}
            if changeable:
                field = match[2]
                row["choices"] = (["empty", *[f"lfo_{i}" for i in range(1, 9)]] if field == "source"
                                  else [*DEST, "depth of an existing direct route"] if field == "destination" else None)
                if field == "amount":
                    row["minimum"], row["maximum"] = -.39, .39
                    row["notes"] = "Absolute raw cap by destination: 0.39, 0.31, 0.11, 0.34, 0.26; nested cap 0.16"
            if route and not changeable:
                row["fixed_value"] = old["default_value"]
                row["fixed_reason"] = "linear maps and up to six live slots"
            if not route:
                row["fixed_reason"] = "original preset supplies conditioning; fixed phase normalization for native repeats"
            inventory.append(row)
            groups[family].append(row)
        if sum(row["changeable"] for group in groups.values() for row in group) != 18:
            raise ValueError(f"{arm} registry does not agree with its six route slots")
        sections.extend([f"### {title}", "", "| Vital control family | Editable fields / inventoried |",
                         "|---|---:|"])
        for family, rows in sorted(groups.items(), key=lambda item: (not any(r["changeable"] for r in item[1]), item[0])):
            n = sum(row["changeable"] for row in rows)
            sections.append(f"| {family} {'✅' if n else '❌'} | {n} / {len(rows)} |")
        count = ("361 edge/STOP logits plus 360 depth values per decoding position" if arm == "autoregressive"
                 else "360 edge logits plus 360 signed-depth velocities per step" if arm == "flow"
                 else "360 edge logits plus 360 signed-depth estimates per pass")
        sections.extend(["", f"The shared representation emits {count}. The training signal is {SIGNALS[arm]}.", ""])
    compact(directory / "controls.jsonl.gz", "".join(json.dumps(r, sort_keys=True) + "\n" for r in inventory))
    (directory / "CONTROL_SCOPE.md").write_text("# Vital control scope\n\n" + "\n".join(sections), encoding="utf-8")


def case_map(cases):
    return {(row["id"], row["view"]): row for row in cases}


def last(arm):
    return arm["cases"][max(arm["cases"], key=int)]


def err(row):
    return row["mel"] if row["mel"] is not None else max(.001, 2 * row["no_routes"])


def clustered_delta(left, right):
    groups = defaultdict(list)
    for key in sorted(left.keys() & right.keys()):
        a, b = left[key], right[key]
        if a["target_edges"] and a["no_routes"] > 1e-6:
            groups[a["family"]].append(err(a) - err(b))
    if not groups:
        return None
    totals = np.array([(sum(group), len(group)) for group in groups.values()])
    samples = np.random.default_rng(193).integers(0, len(totals), (4000, len(totals)))
    boot = totals[samples].sum(axis=1)
    low, high = np.quantile(boot[:, 0] / boot[:, 1], [.025, .975])
    return float(totals[:, 0].sum() / totals[:, 1].sum()), float(low), float(high), len(totals)


def summarize(cases):
    active = [r for r in cases if r["target_edges"]]
    audible = [r for r in active if r["no_routes"] > 1e-6]
    restored = (sum(r["no_routes"] - err(r) for r in audible) / sum(r["no_routes"] for r in audible)
                if audible else float("nan"))
    # Count route outcomes once per patch; endpoints do not change across render views.
    routes = list({row["id"]: row for row in cases}.values())
    total = sum(r["predicted_edges"] + r["target_edges"] for r in routes)
    f1 = 2 * sum(r["matched"] for r in routes) / total if total else float("nan")
    e = np.mean([err(r) for r in audible]) if audible else float("nan")
    return restored, f1, float(e), sum(r["mel"] is not None for r in cases), len(cases), len(audible)


def figure(path, traces):
    fig = Figure(figsize=(10, 5.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for ax, basis, xlabel in zip(axes, ("updates", "seconds"), ("Optimizer updates", "Training minutes per seed")):
        for i, (arm, label) in enumerate(ARMS.items()):
            own = [(key, rows) for key, rows in traces.items() if key.startswith(arm + ":")]
            for line, (key, rows) in enumerate(own):
                x = [row[basis] / (60 if basis == "seconds" else 1) for row in rows]
                ax.plot(x, [1000 * row["mel"] for row in rows], marker="o", color=f"C{i}",
                        linestyle="-" if line == 0 else "--", label=label if line == 0 else None)
                best = [i for i, row in enumerate(rows) if row["improved"]]
                if best:
                    one = best[-1]
                    ax.scatter(x[one], 1000 * rows[one]["mel"], marker="*", s=105, color=f"C{i}")
        ax.set_xlabel(xlabel)
        ax.grid(alpha=.22)
    axes[0].set_ylabel("Native development MEL error × 1,000")
    axes[1].legend(fontsize=7, loc="best")
    fig.savefig(path, dpi=155)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result, traces, counts = (read(args.run / name) for name in ("results.json", "curves.json", "input-counts.json"))
    diversity = read(args.run / "training-diversity.json")
    variants = result["arms"]
    expected = {f"{name}:{seed}" for name in ARMS for seed in result["seeds"]}
    if set(variants) != expected or set(traces) != expected or result["train_loop_seconds"] > 10805:
        raise ValueError("Incomplete comparison or training clock out of bounds")
    test_ids = set(case_map(last(next(iter(variants.values())))))
    for key, arm in variants.items():
        if set(case_map(last(arm))) != test_ids:
            raise ValueError(f"{key} test rows differ from the shared test set")
        improved = [row for row in traces[key] if row["improved"]]
        if not improved or (arm["round"], arm["best_updates"]) != (improved[-1]["round"], improved[-1]["updates"]):
            raise ValueError(f"{key} scored a checkpoint different from the best development checkpoint")
    metrics = {key: summarize(last(arm)) for key, arm in variants.items()}
    routed = {row["id"] for row in last(next(iter(variants.values()))) if row["target_edges"]}
    seeds = result["seeds"]
    table = ["| Arm | Seed | Audible modulation error recovered ↑ | Endpoint F1 ↑ | Audible MEL ↓ | Test renders | Best update |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, label in ARMS.items():
        for seed in seeds:
            key = f"{arm}:{seed}"
            restored, f1, e, accepted, n, _ = metrics[key]
            table.append(f"| {label} | {seed} | {restored:.1%} | {f1:.1%} | {e:.6g} | {accepted} / {n} | {variants[key]['best_updates']:,} |")
    means = {arm: float(np.mean([metrics[f"{arm}:{seed}"][0] for seed in seeds])) for arm in ARMS}
    best = max(means, key=means.get)
    feedback_delta = [100 * (metrics[f"render_editor:{seed}"][0] - metrics[f"editor:{seed}"][0]) for seed in seeds]
    effects = ", ".join(f"{delta:+.1f} points at seed {seed}" for seed, delta in zip(seeds, feedback_delta, strict=True))
    verdict = "The effect reversed across seeds." if min(feedback_delta) < 0 < max(feedback_delta) else ""
    report = ["# Corpus modulation routing from audio", "",
              f"Adding Vital feedback changed recovered modulation error by **{effects}**. {verdict} "
              f"**{ARMS[best]}** had the highest mean recovery ({means[best]:.1%}) on "
              f"**{len(routed)} independent routed source presets**.", "", *table, "",
              "Error recovered is the reduction in original-level stereo MEL distance against the route-free render, "
              "divided by the total route-removal error. Negative values indicate worsening. The acoustic column uses "
              "routed views whose route-removal error exceeded 0.000001. The route metric counts each root once and "
              "aligns interchangeable LFO definitions before comparison. A failed native render receives a predeclared "
              "error of max(0.001, twice the route-free error).", "",
              "## Does revision help?", ""]
    for seed in seeds:
        c, d = (variants[f"{name}:{seed}"]["cases"] for name in ("editor", "render_editor"))
        for label, first, second in (("Editor versus its first guess", c["4"], c["0"]),
                                     ("Vital feedback versus graph-only editor", d["4"], c["4"])):
            pair = clustered_delta(case_map(first), case_map(second))
            if pair:
                delta, low, high, families = pair
                report.append(f"- {label}, seed {seed}. Mean MEL change {delta:+.6g}, with a paired "
                              f"95% family-bootstrap interval [{low:+.6g}, {high:+.6g}] over {families} families.")
        for name, cases in (("Graph editor", c), ("Editor with Vital feedback", d)):
            scores = ", ".join(f"{step} edits {summarize(rows)[0]:.1%}" for step, rows in cases.items())
            report.append(f"- {name}, seed {seed}, recovered modulation error after {scores}.")
    report.extend(["", "## Route recovery details", "",
                   "| Arm | Seed | Complete routes | Nested endpoints | Matched signed-depth MAE |",
                   "|---|---:|---:|---:|---:|"])
    for key, arm in variants.items():
        name, seed = key.split(":")
        roots = list({row["id"]: row for row in last(arm)}.values())
        tally = {metric: sum(row[metric] for row in roots) for metric in ("complete", "target_edges", "nested_target",
                 "nested_matched", "matched", "depth_absolute")}
        depth_error = f"{tally['depth_absolute'] / tally['matched']:.3f}" if tally["matched"] else "—"
        report.append(f"| {ARMS[name]} | {seed} | {tally['complete']} / {tally['target_edges']} | "
                      f"{tally['nested_matched']} / {tally['nested_target']} | {depth_error} |")
    report.extend(["", "## Route-free controls", "",
                   "| Arm | Seed | Route-free presets kept route-free | Added-route rate |",
                   "|---|---:|---:|---:|"])
    for key, arm in variants.items():
        name, seed = key.split(":")
        controls_by_root = {row["id"]: row for row in last(arm) if row["target_edges"] == 0}
        correct = sum(row["predicted_edges"] == 0 for row in controls_by_root.values())
        n = len(controls_by_root)
        false_positive = f"{1 - correct / n:.1%}" if n else "—"
        report.append(f"| {ARMS[name]} | {seed} | {correct} / {n} | {false_positive} |")
    report.extend(["", "The editors often wrote routes into source patches with none. Training augmented real "
                   f"route-free backgrounds with active graphs and left {counts['folds']['train']['examples'] - counts['folds']['train']['routed']} route-free recordings in training. "
                   f"The held-out panel has {len(routed)} routed patches. "
                   "A larger native routed cohort and calibrated route presence are needed before selecting an architecture.", "",
                   "## Validation and data", "",
                   "![Validation curves and best development checkpoints](validation.png)", "",
                   f"The training loop ran for **{result['train_loop_seconds'] / 60:.2f} minutes** across "
                   f"{result['rounds']} rounds, including native development renders. Preparation and final testing "
                   "were timed separately. Stars mark each seed’s selected development checkpoint.", ""])
    for fold, stats in counts["folds"].items():
        report.append(f"- {fold.capitalize()} contains {stats['presets']} independent source presets and "
                      f"{stats['examples']} records, of which {stats['routed']} have active routes.")
    report.extend(["", f"{diversity['native_routed_train_roots']} training roots had routes in the original preset. The training "
                   f"records span {diversity['distinct_routing_topologies']} labeled topologies and "
                   f"{diversity['distinct_preset_and_augmented_graphs']} distinct preset/graph combinations.", "",
                   "Training variants permute MIDI, signed depths and legal LFO assignments, and transplant "
                   "training-only routing graphs onto real route-free patch backgrounds. Test targets retain the "
                   "original routing and use two transfer performances. Original instrument and LFO settings are "
                   "available as conditioning and in the reconstructed patch.", "",
                   "Counts, native QA, individual metrics and the exact timing traces are archived with the report. "
                   "No source presets or audio are included. [Evidence](evidence.json.gz) · "
                   "[Per-arm Vital scope](CONTROL_SCOPE.md) · [Control inventory](controls.jsonl.gz)", ""])
    log = (args.run / "events.log").read_text(encoding="utf-8").splitlines()
    preparation = [line for line in log if "Qualify source/codec round trips" in line]
    elapsed = ((datetime.fromisoformat(preparation[-1].split()[0])
                - datetime.fromisoformat(preparation[0].split()[0])).total_seconds()
               if preparation else None)
    operational = {"preparation_stage_seconds": elapsed, "locked_test_seconds": result.get("test_seconds")}
    report.extend(["## Execution and reproducibility", "",
                   f"Early stopping ended {sum(arm['early_stopped'] for arm in variants.values())} of "
                   f"{len(variants)} seed runs before the time cap. Each selected checkpoint was restored for scoring.",
                   "Corpus preparation starts with the native rendering stage and includes feature caching. "
                   "Execution times and rejection counts are in the machine-readable evidence.",
                   "[Run card](../ISSUE193_CORPUS_ROUTING_CARD.md) · [Issue #193](https://github.com/noisedoctrine/obruxo/issues/193)", ""])
    evidence = {"counts": counts, "test": result, "development": traces, "diversity": diversity,
                "execution": operational}
    compact(args.output / "evidence.json.gz", json.dumps(evidence, sort_keys=True))
    (args.output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    figure(args.output / "validation.png", traces)
    controls(args.output, Path(__file__).resolve().parents[3])


if __name__ == "__main__":
    main()
