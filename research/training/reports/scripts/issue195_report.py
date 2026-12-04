"""Export the primary research metrics, learning curves and Vital control scope."""
from collections import defaultdict
import gzip
import json

from matplotlib.figure import Figure
import numpy as np

from issue195_bank import LABELS


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def scope(output, registry):
    exact = [json.loads(line) for line in registry.read_text(encoding="utf-8").splitlines()]
    rows = []
    sections = ["# Vital control scope", ""]
    for arm in ("single_route", "shape_oracle", "dual_route"):
        counts = defaultdict(lambda: [0, 0])
        for field in exact:
            key = field["control_key"]
            category = field["family"].split(".")[0]
            family = {"modulation": "Modulation routes and maps", "lfo": "LFO playback and shapes",
                      "osc": "Oscillators", "filter": "Filters", "env": "Envelopes",
                      "random": "Random sources", "sample": "Sampler", "chorus": "Chorus",
                      "compressor": "Compressor", "delay": "Delay", "distortion": "Distortion",
                      "eq": "EQ", "flanger": "Flanger", "phaser": "Phaser",
                      "reverb": "Reverb"}.get(category, "Voice, performance and global settings")
            enable = category in ("modulation", "lfo")
            # A different preset can expose different slots; this table counts all eligible slots.
            counts[family][0] += int(enable)
            counts[family][1] += 1
            rows.append({"version": arm, "control_key": key, "family": family,
                         "setting_path": field["data_path"], "status": "eligible" if enable else "fixed",
                         "output_count": 0, "minimum": field["minimum"], "maximum": field["maximum"],
                         "update_method": "controlled preset edit" if enable else "source preset",
                         "supervision": "known intervention label" if enable else "none",
                         "fixed_source": None if enable else "frozen source preset",
                         "mask": "selected LFO or available route slot" if enable else None})
        sections.extend([f"## {arm.replace('_', ' ').title()}", "", "| Vital family | Eligible / inventoried |",
                         "|---|---:|"])
        sections.extend(f"| {name} {'✅' if on else '❌'} | {on} / {n} |" for name, (on, n) in sorted(counts.items()))
        sections.extend(["", "Only the chosen LFO and one or two selected route slots are edited in a render. "
                         "Class scores and regression outputs are evaluated directly.", ""])
    (output / "CONTROL_SCOPE.md").write_text("\n".join(sections), encoding="utf-8")
    (output / "controls.jsonl.gz").write_bytes(gzip.compress("\n".join(map(json.dumps, rows)).encode(), mtime=0))


def report(output, result, registry):
    winner = result["lead"]
    metrics = result["accuracy"][winner]["test"]
    low, high = metrics["interval"]
    n = metrics["families"]
    text = ["# Vital modulation routing probes", "",
            f"Can audio reveal where an LFO is routed on a new patch? The validation-selected "
            f"readout ({winner}) achieved **{pct(metrics['accuracy'])}** four-way balanced accuracy "
            f"across **{n} held-out preset families** versus **25% chance**. "
            f"The 95% family-bootstrap interval was {pct(low)} to {pct(high)}.", "",
            "| Probe readout | Off | Cutoff | Pitch | Volume | Balanced accuracy | 95% interval |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, row in result["accuracy"].items():
        values = row["test"]
        low, high = values["interval"]
        scores = " | ".join(pct(value) for value in (*values["recall"], values["accuracy"]))
        text.append(f"| {arm} | {scores} | {pct(low)} to {pct(high)} |")
    changes = result["audibility"]
    selected = result["accuracy"][winner]
    text.extend(["", f"Matched input-window measurements cleared the repeat-noise and relative-energy threshold "
                 f"on {changes['per_route'][0]}/{n} cutoff, {changes['per_route'][1]}/{n} pitch and "
                 f"{changes['per_route'][2]}/{n} volume interventions.", ""])
    for section in ("all_routes_audible", "one_or_more_quiet"):
        section_result = selected[section]
        if section_result:
            text.append(f"- {section.replace('_', ' ').capitalize()}. {pct(section_result['accuracy'])} accuracy "
                        f"across {section_result['families']} families.")
    text.extend(["", "## Transfer and curve recovery", ""])
    for name, values in result["shape_transfer"].items():
        recalls = ", ".join(pct(r) for r in values["recall"])
        text.append(f"- Shape substitution panel with {name} curves. Recall by destination was {recalls} "
                    f"across {values['families']} families.")
    for name, values in result["performances"].items():
        text.append(f"- MIDI {name}. {pct(values['accuracy'])} accuracy across {values['families']} matched families.")
    shape = result["shape_recovery"]
    if "mse" in shape:
        scores = ", ".join(f"{k} {v:.4f}" for k, v in shape["mse"].items())
        text.append(f"- Curve prediction from known cutoff. On {shape['families']} substitute curves the MSEs were {scores}.")
    if "shape_classification" in shape:
        values = shape["shape_classification"]
        text.append(f"- Known-cutoff shape identification. {pct(values['accuracy'])} accuracy on three "
                    f"categories and {pct(values['ramp_direction'])} recall on the ramp directions across "
                    f"{values['families']} families.")
    pairs = result["pairs"]
    if pairs["renders"]:
        text.append(f"- Two-destination panel. {pct(pairs['exact'])} exact destination sets across "
                    f"{pairs['renders']} rendered pairs. Per-edge rates and distances are in the results.")
    text.extend(["", "## Execution and reproducibility", "",
                 "Eligibility followed the reviewed snapshot. Interventions preserve other modulation routes "
                 "in each source background. Off refers to the experimental LFO route. "
                 "The classifier predicts the experimental edit. Transfer subsets are exploratory.", "",
                 f"Complete quartets were {result['complete']} from requested families {result['requested']}. "
                 "Incomplete or rejected quartets are visible in the render ledger. Quiet accepted renders remain "
                 "in the primary panel. Controls and actual patch labels are available in the inventory and manifest.", "",
                 "![Validation accuracy versus independent training families](learning-curve.png)", "",
                 "[Results](results.json) · [Manifest](manifest.json) · [Render outcomes](renders.jsonl) · "
                 "[Vital control scope](CONTROL_SCOPE.md) · [Control inventory](controls.jsonl.gz)", ""])
    (output / "REPORT.md").write_text("\n".join(text), encoding="utf-8")
    fig = Figure(figsize=(6, 3.5), layout="constrained")
    ax = fig.subplots()
    for draw in sorted({row["draw"] for row in result["learning_curve"]}):
        rows = [row for row in result["learning_curve"] if row["draw"] == draw]
        ax.plot([r["families"] for r in rows], [100 * r["accuracy"] for r in rows], marker="o", alpha=.65)
    ax.axhline(25, color="gray", linestyle=":")
    ax.set(xlabel="Independent training families", ylabel="Development balanced accuracy (%)",
           title=f"Data efficiency of the {winner} readout")
    fig.savefig(output / "learning-curve.png", dpi=160)
    scope(output, registry)
