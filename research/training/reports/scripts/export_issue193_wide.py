"""Export vetted, metadata-only results and native validation curves."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

ARMS = {"one_pass": "One-pass route predictor", "editor": "Graph editor", "listening": "Editor with Vital feedback"}
SIGNAL = {"one_pass": "route count classification and masked native-field supervision",
          "editor": "supervised repair actions on corrupted graphs",
          "listening": "same supervised repairs conditioned on current native audio"}
CAP = 16


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(path, payload):
    path.write_bytes(gzip.compress(payload.encode("utf-8"), mtime=0))


def control_evidence(output, registry):
    template = [json.loads(line) for line in registry.read_text(encoding="utf-8").splitlines()]
    inventory, text = [], ["# Control scope", ""]
    for arm, title in ARMS.items():
        groups = defaultdict(list)
        for field in template:
            key = field["control_key"]
            match = re.fullmatch(r"modulation_(\d+)_(source|destination|amount|power|bipolar|stereo)", key)
            route = key.startswith("modulation")
            editable = bool(match and int(match[1]) <= CAP)
            family = ("Routing endpoints and attributes" if match else "Route bypass and custom maps") if route else {
                "osc": "Oscillators and waveforms", "sample": "Sampler and assets", "filter": "Main filters and FX filter",
                "lfo": "LFO settings and curves", "env": "Envelopes", "envelope": "Envelopes",
                "random": "Random sources", "chorus": "Chorus", "compressor": "Compression", "reverb": "Reverb",
                "delay": "Delay", "distortion": "Distortion", "eq": "EQ", "flanger": "Flanger", "phaser": "Phaser",
            }.get(key.split("_", 1)[0], "Voice, global and performance controls")
            row = {**field, "experiment_id": "issue193_wide_routing", "variant": arm, "scope_family": family,
                   "changeable": editable, "status": "predicted" if editable else "disabled" if route else "fixed",
                   "fixed_source": None if editable else "empty linear route template" if route else "native source preset",
                   "fixed_value": field["default_value"] if route and not editable else None,
                   "fixed_reason": None if editable else "inactive path or inherited source state",
                   "head_outputs": None if editable else 0, "output_type": "shared route fields" if editable else "fixed",
                   "active_condition": "decoded live route in positions 1 to 16" if editable else None,
                   "update_method": "AdamW on prediction head" if editable else "none",
                   "gradient_path": "through prediction head" if editable else "none",
                   "training_signal": SIGNAL[arm] if editable else "none"}
            if editable:
                attr = match[2]
                if attr == "amount":
                    row.update(minimum=-1., maximum=1.)
                elif attr == "power":
                    row.update(minimum=-10., maximum=10.)
                elif attr in ("bipolar", "stereo"):
                    row.update(choices=[0, 1])
                else:
                    row["choices"] = ("32 registered sources" if attr == "source" else
                                      "303 direct destinations and up to 32 amount/power references")
            groups[family].append(row)
            inventory.append(row)
        if sum(row["changeable"] for rows in groups.values() for row in rows) != 6 * CAP:
            raise ValueError(f"{arm} registry does not match the predicted scope")
        text.extend([f"## {title}", "", "| Vital control family | Editable / inventoried |", "|---|---:|"])
        for family, rows in sorted(groups.items(), key=lambda it: (not any(r["changeable"] for r in it[1]), it[0])):
            count = sum(r["changeable"] for r in rows)
            text.append(f"| {family} {'✅' if count else '❌'} | {count} / {len(rows)} |")
        dense = ("17 route-count logits and 371 outputs per route query for up to 16 queries"
                 if arm == "one_pass" else "four action logits, 16 route-index logits and 371 shared route outputs per step")
        text.extend(["", f"The head emits {dense}. Training uses {SIGNAL[arm]}.", ""])
    compact(output / "controls.jsonl.gz", "".join(json.dumps(row, sort_keys=True) + "\n" for row in inventory))
    (output / "CONTROL_SCOPE.md").write_text("\n".join(text), encoding="utf-8")


def final(arm):
    return arm["cases"][max(arm["cases"], key=int)]


def penalty(row):
    return row["transfer"] if row["transfer"] is not None else max(.003, 2 * row["no_route"])


def acoustic(rows):
    audible = [row for row in rows if row["audible"]]
    return 1 - sum(penalty(row) for row in audible) / sum(row["no_route"] for row in audible)


def map_cases(rows):
    return {(row["id"], row["view"]): row for row in rows}


def paired(left, right):
    a, b = map_cases(left), map_cases(right)
    if set(a) != set(b):
        raise ValueError("Paired arms scored different test views")
    groups = defaultdict(list)
    for key in sorted(a):
        row = a[key]
        if row["audible"]:
            groups[row["family"]].append((penalty(b[key]) - penalty(row), row["no_route"]))
    sums = np.array([np.sum(group, axis=0) for group in groups.values()])
    if not len(sums):
        raise ValueError("No audible groups")
    counts = np.random.default_rng(194).integers(len(sums), size=(5000, len(sums)))
    joined = sums[counts].sum(axis=1)
    ratio = sums.sum(axis=0)
    return ratio[0] / ratio[1], *np.quantile(joined[:, 0] / joined[:, 1], [.025, .975]), len(groups)


def metrics(rows):
    roots = list({row["id"]: row for row in rows}.values())
    total_edges = sum(row["target"] + row["predicted"] for row in roots)
    matches = sum(row["matches"] for row in roots)
    return {"recover": acoustic(rows), "f1": 2 * matches / max(1, total_edges),
            "depth": sum(row["depth_error"] for row in roots) / matches if matches else None,
            "complete": sum(row["complete"] for row in roots), "total": sum(row["target"] for row in roots),
            "nested": sum(row["nested_matches"] for row in roots),
            "nested_total": sum(row["nested_target"] for row in roots),
            "empty_ok": sum(row["target"] == 0 and row["predicted"] == 0 for row in roots),
            "empty": sum(row["target"] == 0 for row in roots),
            "accepted": sum(row["transfer"] is not None for row in rows)}


def curves(output, traces):
    fig = Figure(figsize=(9.8, 4.2), layout="constrained")
    FigureCanvasAgg(fig)
    panels = fig.subplots(1, 2)
    for ax, xkey, unit in zip(panels, ("updates", "seconds"), ("Optimizer updates", "Training minutes per seed")):
        for i, (arm, title) in enumerate(ARMS.items()):
            variants = sorted(key for key in traces if key.startswith(f"{arm}:"))
            for j, key in enumerate(variants):
                trace = traces[key]
                x = [row[xkey] / (60 if xkey == "seconds" else 1) for row in trace]
                y = [1000 * row["score"] for row in trace]
                best = max(index for index, row in enumerate(trace) if row["improved"])
                ax.plot(x, y, marker="o", color=f"C{i}", linestyle="-" if j == 0 else "--",
                        label=title if j == 0 else None)
                ax.scatter(x[best], y[best], marker="*", s=110, color=f"C{i}")
        ax.set_xlabel(unit)
        ax.grid(alpha=.25)
    panels[0].set_ylabel("Native development MEL × 1,000")
    panels[1].legend(fontsize=8)
    fig.savefig(output, dpi=158)


def verify(result, traces, qualified):
    arms = result["arms"]
    seeds = result["seeds"]
    expected = {f"{arm}:{seed}" for arm in ARMS for seed in seeds}
    if set(arms) != expected or set(traces) != expected or result["training_seconds"] > 10805:
        raise ValueError("Incomplete comparison or training time exceeded")
    views = set(map_cases(final(next(iter(arms.values())))))
    if len(views) != 2 * qualified["test"]["roots"]:
        raise ValueError("Unexpected number of locked views")
    for key, arm in arms.items():
        best = [row for row in traces[key] if row["improved"]][-1]
        if (arm["round"], arm["updates"]) != (best["round"], best["updates"]):
            raise ValueError("Final evaluation used a different checkpoint from development")
        if any(set(map_cases(rows)) != views for rows in arm["cases"].values()):
            raise ValueError("Incomplete test panel for " + key)
    for seed in seeds:
        editor, listening = (arms[f"{arm}:{seed}"]["cases"]["0"] for arm in ("editor", "listening"))
        if editor != listening:
            raise ValueError("The editors used different starting predictions")
    return views


def report(output, result, traces, qualification, training, membership):
    views = verify(result, traces, qualification)
    arms, seeds = result["arms"], result["seeds"]
    table = ["| Arm | Seed | Modulation error recovered ↑ | Endpoint F1 ↑ | Complete routes ↑ | Route-free kept | Accepted renders |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, label in ARMS.items():
        for seed in seeds:
            m = metrics(final(arms[f"{arm}:{seed}"]))
            table.append(f"| {label} | {seed} | {m['recover']:.1%} | {m['f1']:.1%} | {m['complete']} / {m['total']} "
                         f"| {m['empty_ok']} / {m['empty']} | {m['accepted']} / {len(views)} |")
    comparisons = []
    for seed in seeds:
        editor = arms[f"editor:{seed}"]["cases"]
        listening = arms[f"listening:{seed}"]["cases"]
        for label, a, b in (("Graph editor versus its initial guess", editor["3"], editor["0"]),
                            ("Vital feedback versus graph-only editor", listening["3"], editor["3"])):
            diff, lower, upper, groups = paired(a, b)
            comparisons.append((seed, label, diff, lower, upper, groups))
    feedback = [row for row in comparisons if row[1].startswith("Vital")]
    effects = ", ".join(f"{100 * row[2]:+.1f} points at seed {row[0]}" for row in feedback)
    text = ["# Broad corpus modulation routing", "",
            f"On unseen performances from **{qualification['test']['audible_roots']} routed test presets with measurable "
            f"modulation**, the effect of adding native feedback was **{effects}** compared with graph-only editing. "
            "The paired estimates for revision and listening are below.", "", *table, "",
            "Recovered error is the fraction of baseline route-removal stereo spectral error restored by the model. "
            "Negative values mean the prediction increased error. Endpoint F1 uses dependency-aware alignment. "
            "Complete routes require the correct endpoints and mode flags and at most 0.15 normalized depth and "
            "power error. Native failures use the predeclared error of max(0.003, twice the matched no-route error).", "",
            "## Revision and listening", ""]
    for seed, label, value, low, high, groups in comparisons:
        text.append(f"- {label}, seed {seed}. {100 * value:+.1f} percentage points of recovered error. "
                    f"Paired 95% family-bootstrap interval [{100 * low:+.1f}, {100 * high:+.1f}] over {groups} groups.")
    for seed in seeds:
        for arm in ("editor", "listening"):
            stages = arms[f"{arm}:{seed}"]["cases"]
            order = ", ".join(f"step {step} {acoustic(stages[step]):.1%}" for step in sorted(stages, key=int))
            text.append(f"- {ARMS[arm]}, seed {seed}, recovered error by edit step. {order}.")
    text.extend(["", "## Depth and nested routes", "",
                 "| Arm | Seed | Matched normalized depth MAE | Nested endpoints recovered |",
                 "|---|---:|---:|---:|"])
    for arm, label in ARMS.items():
        for seed in seeds:
            m = metrics(final(arms[f"{arm}:{seed}"]))
            depth = "—" if m["depth"] is None else f"{m['depth']:.3f}"
            text.append(f"| {label} | {seed} | {depth} | {m['nested']} / {m['nested_total']} |")
    text.extend(["", "Nested-route performance is descriptive on the available test cohort.", "",
                 "## Dataset", "",
                 "| Split | Independent source presets | Qualified examples | Audible routed roots / families | Nested roots |",
                 "|---|---:|---:|---:|---:|"])
    for fold, row in (("Training", training["train"]), ("Development", qualification["dev"]),
                      ("Locked test", qualification["test"])):
        audible = ("—" if fold == "Training" else f"{row['audible_roots']} / {row['audible_groups']}")
        text.append(f"| {fold} | {row['roots']} | {row['examples']} | {audible} | {row['nested_roots']} |")
    text.extend(["", f"Training examples cover {training['train']['typed_topologies']} typed topologies. "
                 "Augmentation permutes or scales depths and removes legal leaves on training source presets. "
                 "Validation and test preserve the native source graphs. All models receive the other synth settings "
                 "and the native LFO shapes, so the inference task isolates routing.", "",
                 "## Execution and reproducibility", "",
                 f"The training loop took **{result['training_seconds'] / 60:.2f} minutes** including native checkpoint "
                 f"selection across {result['rounds']} rounds. {sum(arm['early_stopped'] for arm in arms.values())} "
                 f"of {len(arms)} seed runs reached early stopping. Locked test scoring took "
                 f"{result['test_seconds'] / 60:.2f} minutes. Stars mark the checkpoints used for test.", "",
                 "![Native development curves](validation.png)", "",
                 "[Run card](../ISSUE193_WIDE_ROUTING_CARD.md) · [Control scope](CONTROL_SCOPE.md) · "
                 "[Exact control inventory](controls.jsonl.gz) · [Per-view test evidence](evidence.json.gz)", ""])
    (output / "REPORT.md").write_text("\n".join(text), encoding="utf-8")
    evidence = {"results": result, "development": traces, "qualification": qualification,
                "training": training, "membership": membership["counts"], "comparisons": comparisons}
    compact(output / "evidence.json.gz", json.dumps(evidence, sort_keys=True))


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("run", type=Path)
    parse.add_argument("output", type=Path)
    args = parse.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = tuple(read(args.run / name) for name in ("results.json", "curves.json", "qualification.json",
                                                     "training-inputs.json", "membership.json"))
    report(args.output, *files)
    curves(args.output / "validation.png", files[1])
    registry = Path(__file__).resolve().parents[3] / "modelling/control_scope/stage_a_controls.jsonl"
    control_evidence(args.output, registry)


if __name__ == "__main__":
    main()
