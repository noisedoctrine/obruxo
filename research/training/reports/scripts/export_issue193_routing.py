"""Export the exact control inventory and compact evidence for the Issue 193 report."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re

from run_issue193_routing import RESEARCH, read
from run_surrogate_pilot import scope_family

from obruxo_data.hashing import canonical_sha256
from issue193_routing_data import AMOUNT_LIMITS, BASE, DESTINATIONS, SHAPES, SLOTS, SOURCES, decode


VARIANTS = ("autoregressive", "parallel", "label-continuation", "audio-preference")


def output_fields():
    fields = {name: {"head_outputs": 1, "output_type": "continuous", "minimum": lower, "maximum": upper,
                     "training_signal": "MSE on normalized target"}
              for name, lower, upper in BASE}
    for index in (1, 2):
        condition = f"LFO {index} is a source of a predicted or labeled route"
        prefix = f"lfo_{index}"
        fields[f"{prefix}_curve"] = {"head_outputs": len(SHAPES), "output_type": "categorical",
                                     "choices": [shape[0] for shape in SHAPES], "active_condition": condition,
                                     "training_signal": "shape cross-entropy when the LFO is used"}
        for suffix, lower, upper in (("frequency", -.75, 2.25), ("phase", 0., 1.)):
            fields[f"{prefix}_{suffix}"] = {"head_outputs": 1, "output_type": "continuous", "minimum": lower,
                                          "maximum": upper, "active_condition": condition,
                                          "training_signal": "masked normalized playback MSE",
                                          "notes": "quarter-step raw rate" if suffix == "frequency" else "raw cycle fraction"}
    destinations = [*DESTINATIONS, *(f"modulation_{slot}_amount" for slot in SLOTS[:-1])]
    for index, slot in enumerate(SLOTS):
        condition = f"slot {slot} is live"
        fields[f"modulation_{slot:02d}_source"] = {"head_outputs": len(SOURCES) + 1, "output_type": "categorical",
                                                  "choices": [*SOURCES, "STOP"],
                                                  "training_signal": "source and presence cross-entropy",
                                                  "notes": "STOP decodes to an empty slot"}
        fields[f"modulation_{slot:02d}_destination"] = {
            "head_outputs": len(destinations), "output_type": "categorical", "choices": destinations,
            "active_condition": condition, "training_signal": "masked endpoint cross-entropy",
            "notes": f"At position {index + 1}, mask repeat destinations and depth references without an earlier direct route."}
        fields[f"modulation_{slot}_amount"] = {
            "head_outputs": 1, "output_type": "continuous", "minimum": -max(AMOUNT_LIMITS),
            "maximum": max(AMOUNT_LIMITS), "active_condition": condition,
            "training_signal": "masked MSE on the normalized signed amount",
            "notes": f"Codec scales by destination {dict(zip(DESTINATIONS, AMOUNT_LIMITS, strict=True))} or 0.16 for an indexed depth."}
    return fields


def fixed_value(row, settings):
    key = row["vital_key"]
    if key in settings:
        return settings[key], None
    path = row["data_path"] or ""
    match = re.fullmatch(r"settings\.(\w+)\[(\d+)\](?:\.(\w+))?", path)
    if match:
        family, index, field = match.groups()
        value = settings[family][int(index)]
        if field is not None:
            return value.get(field), None
        return row["default_value"], canonical_sha256(value)
    return row["default_value"], row["data_sha256"]


def disabled_reason(row, settings):
    key, instance = row["control_key"], row["instance"]
    if key.startswith("modulation_"):
        if instance not in SLOTS:
            return "slot has no live routes in this pilot"
        if row["family"] == "modulation.mapping_curve":
            return "pilot uses linear routing"
    if ((key.startswith("env_") and instance != 1) or (key.startswith("lfo_") and instance not in (1, 2))
            or key.startswith("random_")):
        return "component is never used as a modulation source"
    match = re.match(r"^(osc_[123]|filter_[12]|sample)(?:_|$)", key)
    if match and settings.get(match[1] + "_on") == 0.:
        return "component stays off in the native template"
    effects = ("chorus", "compressor", "delay", "distortion", "eq", "filter_fx", "flanger", "phaser", "reverb")
    if any(key.startswith(effect + "_") and settings.get(effect + "_on") == 0. for effect in effects):
        return "effects stay off in the native template"
    return None

def controls():
    source = RESEARCH / "modelling/control_scope/stage_a_controls.jsonl"
    template = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    fields = output_fields()
    settings = decode({"base": [.5, .5, .5], "lfos": [[0, .5, 0.], [0, .5, 0.]], "routes": []})["settings"]
    records = []
    for name in VARIANTS:
        for old in template:
            key = old["control_key"]
            family = scope_family(old)
            if key.startswith("random_"):
                family = "Random modulators"
            elif family == "LFOs and random sources":
                family = "LFO playback and curves"
            row = {**old, "variant": name, "experiment_id": "issue193_clap_routing", "scope_family": family,
                   "status": "fixed", "fixed_reason": "Issue 193 native template", "changeable": False,
                   "head_outputs": 0, "output_type": "fixed", "update_method": "fixed native template",
                   "training_signal": "none", "gradient_path": "none"}
            row["fixed_value"], row["data_sha256"] = fixed_value(row, settings)
            reason = disabled_reason(row, settings)
            if reason:
                row.update(status="disabled", fixed_reason=reason)
            if key in fields:
                routing = key.startswith("modulation_")
                signal = fields[key]["training_signal"]
                update = "supervised AdamW"
                gradient = "backpropagation through the prediction head"
                if name in ("label-continuation", "audio-preference") and not routing:
                    update = "inherited prediction with frozen weights during continuation"
                if name == "audio-preference" and routing:
                    update = "AdamW on native-render candidate preferences"
                    gradient = "pairwise loss on candidate confidence and normalized amount errors"
                    signal = "changed-MIDI Vital MEL ranking of candidate routes"
                row.update(fields[key], status="predicted", changeable=True, fixed_value=None, fixed_reason=None,
                           data_sha256=None, update_method=update, gradient_path=gradient, training_signal=signal)
            records.append(row)
        own = [row for row in records if row["variant"] == name]
        if len(own) != 979 or sum(row["changeable"] for row in own) != 27 or sum(row["head_outputs"] for row in own) != 97:
            raise ValueError(f"{name} control scope does not match the decoder")
    return records


def pack(path, value, *, lines=False):
    text = "\n".join(json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for item in value) if lines else json.dumps(value, sort_keys=True, separators=(",", ":"))
    path.write_bytes(gzip.compress((text + "\n").encode(), mtime=0))


def plot_validation(path, curves):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.4, 4), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    figure.suptitle("Issue 193 · Validation during supervised training", x=.06, ha="left", weight="bold")
    for axis, (arm, title, color) in zip(axes, (
        ("autoregressive", "Autoregressive", "#176985"),
        ("parallel", "Parallel", "#996315"),
    ), strict=True):
        rows = curves[arm]["trace"]
        updates = [row["update"] for row in rows]
        loss = [row["dev_teacher_forced_loss"] for row in rows]
        best = min(range(len(loss)), key=loss.__getitem__)
        axis.plot(updates, loss, color=color, linewidth=2, marker="o", markersize=4)
        axis.scatter(updates[best], loss[best], s=64, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        axis.annotate(f"Low {loss[best]:.2f} at {updates[best]}", (updates[best], loss[best]),
                      xytext=(-8, -19), textcoords="offset points", ha="center", fontsize=9, color=color)
        axis.set(title=title, xlabel="Optimizer updates", xlim=(-5, 247), ylim=(2.35, 5.5),
                 xticks=(0, 60, 120, 180, 240))
        axis.grid(axis="y", color="#e1e6ed")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Validation label loss (lower is better)")
    figure.savefig(path, dpi=160)


def plot_native_validation(path, development):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    series = (
        (("autoregressive", "Autoregressive", "#176985"),
         ("parallel", "Parallel", "#996315")),
        (("label-continuation", "Continued labels", "#63833b"),
         ("audio-preference", "Native-audio preference", "#8e4d84")),
    )
    figure = Figure(figsize=(10, 4.8), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    figure.suptitle("Issue 193 · Native Vital validation on changed MIDI", x=.06, ha="left", weight="bold")
    for axis, panel, title, x_label in zip(
        axes, series, ("Supervised training", "Continuation from autoregressive"),
        ("Supervised updates", "Additional updates"), strict=True,
    ):
        for name, label, color in panel:
            rows = development["curves"][name]
            updates = [row["update"] for row in rows]
            scores = [1_000 * row["metrics"]["mean_mel"] for row in rows]
            best = min(range(len(scores)), key=scores.__getitem__)
            axis.plot(updates, scores, color=color, label=label, linewidth=2, marker="o", markersize=4)
            axis.scatter(updates[best], scores[best], s=52, facecolor="white", edgecolor=color,
                         linewidth=1.6, zorder=3)
        axis.set(title=title, xlabel=x_label, xticks=updates)
        axis.grid(axis="y", color="#e1e6ed")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="upper right", frameon=False)
    axes[0].set_ylabel("Mean development MEL-log1p × 1,000 ↓")
    figure.savefig(path, dpi=160)


def export_native_validation(source, output):
    native = read(source / "validation-native-curves.json")
    pack(output / "validation-native-curves.json.gz", native)
    plot_native_validation(output / "native-validation-curves.png", native)


def export(source, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = controls()
    pack(output / "controls.jsonl.gz", rows, lines=True)
    tables = []
    for name in VARIANTS:
        groups = defaultdict(list)
        for row in rows:
            if row["variant"] == name:
                groups[row["scope_family"]].append(row)
        tables.extend((f"### {name}", "", "| Vital family | Changeable / total | Head outputs |",
                       "|---|---:|---:|"))
        for label, group in groups.items():
            changeable = sum(row["changeable"] for row in group)
            icon = "✅" if changeable else "❌"
            tables.append(f"| {label} {icon} | {changeable} / {len(group)} | {sum(row['head_outputs'] for row in group)} |")
        tables.extend(("| **Total** | **27 / 979** | **97** |", ""))
    (output / "control-tables.md").write_text("\n".join(tables), encoding="utf-8")
    if (source / "results.json").exists():
        files = ("results", "learning-curves", "development", "heldout-cases", "training-candidates",
                 "dataset-plan", "experiment-plan")
        evidence = {name: read(source / f"{name}.json") for name in files}
        pack(output / "evidence.json.gz", evidence)
        plot_validation(output / "validation-curves.png", evidence["learning-curves"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
    if args.validation is not None:
        export_native_validation(args.validation, args.output)
