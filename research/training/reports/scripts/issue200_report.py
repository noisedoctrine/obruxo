"""Write the held-out comparison and the Vital control inventory."""
import json

from issue193_corpus_prepare import read
from issue198_data import CAP, DEST, FIELDS, SOURCES, template_settings


QUESTIONS = {
    "assignments": ("Can audio distinguish which oscillator is modulated?", ("paired_correct", "measurable", "swap_equivalent")),
    "components": ("Does knowing each oscillator improve route binding?", ("oscillator_pair_correct", "edited_and_preserved")),
    "temporal": ("Does training on real hosts improve temporal LFO recovery?", ("trace_mae", "curve_mae", "recovery")),
    "paired-edits": ("Does paired supervision preserve untouched routes?", ("edited_and_preserved", "delta_exact", "spurious_edit")),
    "shared-source": ("Can the predicted wiring reproduce a later LFO edit?", ("correct", "edit_recovery")),
}


def inventory(args):
    trial = args.experiment
    graph = trial in ("components", "paired-edits")
    counts = (CAP if graph else 1 if trial == "temporal" else 2,
              2 if trial == "shared-source" else 1 if trial == "temporal" else 0,
              2 if trial == "assignments" else 0)
    fields = []
    for name, value in template_settings().items():
        if name == "modulations":
            fields.extend(f"modulations.{i}.{field}" for i in range(1, 65)
                          for field in ("source", "destination", "line_mapping"))
        elif name in ("lfos", "wavetables", "custom_warps", "random_values"):
            fields.extend(f"{name}.{i}" for i in range(1, len(value) + 1))
        else:
            fields.append(name)
    with (args.output / "controls.jsonl").open("w", encoding="utf-8") as out:
        for name in fields:
            endpoint = name.startswith("modulations.") and name.endswith((".source", ".destination"))
            depth = name.startswith("modulation_") and name.endswith("_amount")
            route_knob = name.startswith("modulation_") and name.rsplit("_", 1)[-1] in FIELDS
            curve = name.startswith("lfos.")
            oscillator = name.startswith(("osc_", "wavetables.", "custom_warps.")) or any(
                f"_osc{i}_" in name for i in range(1, 4))
            predicted = (graph and (endpoint or depth) or trial == "temporal" and curve
                         or trial == "shared-source" and name.startswith("modulations.") and name.endswith(".source"))
            intervention = (endpoint or route_knob or counts[1] and (curve or name.startswith("lfo_"))
                            or counts[2] and oscillator)
            choices = None
            if endpoint:
                choices = ([f"lfo_{i}" for i in range(1, SOURCES + 1)] if name.endswith(".source") else
                           ["filter_1_cutoff", "filter_2_cutoff"] if trial == "temporal" else DEST)
            out.write(json.dumps({"experiment": trial, "field": name,
                                  "status": "predicted_when_selected" if predicted else
                                  "intervention_when_selected" if intervention else "fixed",
                                  "choices": choices, "output_representation": (
                                      "97 curve coordinates" if curve else "route source, target or signed depth"
                                  ) if predicted else None,
                                  "loss": ("framewise ridge regression" if curve else "source-sharing classification"
                                           if trial == "shared-source" else "route set supervision") if predicted else None,
                                  "fixed_source": "preset or specified host", "selection": "case-specific legal instances"
                                  if predicted or intervention else None}) + "\n")
    return counts


def export(args):
    output = args.output
    title, selected = QUESTIONS[args.experiment]
    metrics = read(output / "summary.json")
    if not metrics:
        raise ValueError("No scoreable evaluation cases survived")
    routes, lfos, oscillators = inventory(args)
    rows = ["# " + title, "",
            "The table shows held-out performance. Each family contributes its mean over accepted cases. "
            "The intervals resample held-out families.", "",
            "| Panel | Metric | Cases | Families | Mean | 95% interval |",
            "|---|---|---:|---:|---:|---|"]
    for panel, values in metrics.items():
        for name in selected:
            v = values[name]
            if v["cases"]:
                span = ", ".join(f"{x:.3f}" for x in v["ci95"]) if v["ci95"] else "—"
                rows.append(f"| {panel} | {name.replace('_', ' ')} | {v['cases']} | {v['families']} | "
                            f"{v['family_mean']:.3f} | {span} |")
    rows += ["", "[All metrics](summary.json) · [Cases](cases.json) · [Membership](membership.json) · "
             "[Protocol](protocol.json) · [Inventory](controls.jsonl)", "", "## Vital control scope", "",
             "| Family | Addressed per case |", "|---|---:|", f"| Direct routing ✅ | up to {routes} / 64 |"]
    rows += [f"| LFO waveform and playback {'✅' if lfos else '❌'} | {lfos} / 8 |",
             f"| Whole oscillator relabeling {'✅' if oscillators else '❌'} | {oscillators} / 3 |",
             "| Sample, filters, effects, envelopes and global controls ❌ | fixed host |", "",
             "The experiment card identifies controlled interventions, predictions, and supplied context.", ""]
    (output / "REPORT.md").write_text("\n".join(rows), encoding="utf-8")
