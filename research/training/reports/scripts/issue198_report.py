"""Write the Issue 198 findings and validation plots from durable results."""
import json


ARMS = ("retrieval", "flat-198", "factored-198", "flat-733", "factored-733")
DISPLAY = {"retrieval": "Preset retrieval", "flat-198": "Flat (seed 198)", "flat-733": "Flat (seed 733)",
           "factored-198": "Factored (seed 198)", "factored-733": "Factored (seed 733)"}


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report_files(output):
    data = read(output / "results.json")
    sample = read(output / "data-summary.json")
    graph = data["graph"]
    panels = {"native": "Untouched presets", "edited": "Controlled edits", "two_oscillators_A": "Only oscillator A routed",
              "two_oscillators_B": "Only oscillator B routed", "two_oscillators_both": "Both oscillators routed"}
    two = "two_oscillators"
    change = [(graph[f"factored-{s}"].get(two, {}).get("oscillator_set"),
               graph[f"flat-{s}"].get(two, {}).get("oscillator_set")) for s in (198, 733)]
    differences = [f - q for f, q in change if f is not None and q is not None]
    intervals = [data["family_intervals"].get(two, {}).get(f"factored-{s} vs flat-{s}", {}).get("oscillator_set")
                 for s in (198, 733)]
    advantage = all(ci and ci[0] > 0 for ci in intervals)
    disadvantage = all(ci and ci[1] < 0 for ci in intervals)
    takeaway = ("The factored head picked the right oscillator set more often in both seeds."
                if advantage else "The flat head picked the right oscillator set more often in both seeds."
                if disadvantage else "This comparison did not establish a winner for picking the right oscillator set.")
    if differences:
        change_note = " Factored minus flat was " + " and ".join(f"{100 * v:+.1f}" for v in differences) + " percentage points across seeds."
    else:
        change_note = " The accepted test set has no eligible oscillator-instance cases."
    lines = ["# Predicting an editable Vital LFO routing graph from audio", "",
             "Can one pass from audio identify which oscillator is modulated when two are active? " + takeaway + change_note,
             "", "Route F1 rewards finding the correct source and destination together. Oscillator accuracy requires the "
             "whole set of modulated oscillators to be correct on patches with exactly two active oscillators and at least "
             "one oscillator route in scope.", "",
             "| First prediction | Untouched route F1 | Edited route F1 | Correct oscillator set | Correct route count, untouched | Transfer recovery, edited |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in ARMS:
        g = graph[name]
        audio = data["transfer"].get("edited", {}).get("arms", {}).get(name, {})
        lines.append("| " + " | ".join((DISPLAY[name], pct(g.get("native", {}).get("f1")),
            pct(g.get("edited", {}).get("f1")), pct(g.get(two, {}).get("oscillator_set")),
            pct(g.get("native", {}).get("count")), pct(audio.get("median_recovery")))) + " |")
    train, test = sample["train"], sample["test"]
    oscillator = graph["retrieval"].get(two, {})
    lines += ["", f"Training used {train['presets']:,} distinct presets from {train['families']:,} groups "
              f"and {train['rows']:,} audio examples. Test used {test['presets']:,} presets from {test['families']:,} held-out groups "
              f"and {test['rows']:,} examples. The oscillator comparison covers {oscillator.get('n', 0):,} examples "
              f"from {oscillator.get('presets', 0):,} presets and {oscillator.get('families', 0):,} groups. "
              f"Retrieval compared each query with {data['retrieval_gallery']:,} untouched training presets.", "",
              "## Where the errors occur", "",
              "| Test panel | Cases | Retrieval | Flat 198 | Factored 198 | Flat 733 | Factored 733 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key, title in panels.items():
        g = graph["retrieval"].get(key, {})
        metric = "oscillator_set" if key.startswith(two) else "exact"
        label = title if metric == "oscillator_set" else title + ", exact route graph"
        values = " | ".join(pct(graph[arm].get(key, {}).get(metric)) for arm in ARMS)
        lines.append(f"| {label} | {g.get('n', 0):,} | {values} |")
    lines += ["", "| Head | Correct oscillator set, audio alone | Given the true component list |",
              "|---|---:|---:|"]
    for arm in ARMS[1:]:
        lines.append(f"| {DISPLAY[arm]} | {pct(graph[arm].get(two, {}).get('oscillator_set'))} | "
                     f"{pct(graph[arm + '-inventory'].get(two, {}).get('oscillator_set'))} |")
    lines += ["", "The diagnostic uses the same checkpoints. Training exposes the true component list for about one quarter of batches' examples. "
              "The main test leaves it blank. The diagnostic also masks destination logits for inactive components.", "",
              "## Evidence limits", "",
              "- The paired intervals resample held-out preset groups, preserving paired comparisons and all variants within each group. "
              "They measure variation across those groups at a fixed seed. They do not estimate variation across additional training seeds.",
              "- The corpus was screened against the native contract. The editable graph is a subset of real presets' routing. "
              "Controls, patch components, and routes outside that subset are supplied for transfer rendering.",
              "- Stereo log-mel distance compares each first prediction to the reference on a different MIDI phrase. "
              "Recovery of 0% matches removing all editable routes, while 100% reaches repeat-render error. "
              "Negative values are worse than removal. The table uses the shared panel with an audible reference effect and accepted renders for every arm.",
              "- Because MIDI is held fixed within a preset's controlled contrast, each variant is one paired intervention, not an independent performance.", "",
              "## Execution and reproducibility", "",
              "The models used the same frozen CLAP music time tokens and stereo features, set matching, signed depth loss and training schedule. "
              "Checkpoint selection used validation route F1 and oscillator-set accuracy. First predictions were scored before rendering. "
              "The audio comparison rendered one patch per blind prediction on a separate phrase.", "",
              "[Full results](results.json) · [Per-preset predictions](predictions.json) · [Training curves](validation-curves.png) · "
              "[Corpus counts](data-summary.json) · [Control inventory](controls.jsonl)", ""]
    for title, destination in (("Flat", "13 concrete destination logits"), ("Factored", "5 component and 5 control logits")):
        lines += [f"## {title} control scope", "",
                  "| Family | Instance coverage | Prediction or treatment |", "|---|---:|---|",
                  "| Direct route slots ✅ | up to 8 / 64 | One presence logit and one signed depth output per learned slot |",
                  "| LFO sources ✅ | 8 / 8 | 8 source logits per slot |",
                  f"| Oscillator and filter targets ✅ | 13 | {destination} per slot |",
                  "| LFO shapes, rates, phase and other settings ❌ | 0 / 8 | Supplied preset |",
                  "| Non-LFO sources and nested routing ❌ | 0 | Preserved from supplied preset |",
                  "| Route curve, bipolar, stereo and power ❌ | 0 / 64 | Outside editable subgraph or neutral on a new route |",
                  "| Oscillator, sampler and filter controls ❌ | 0 | Supplied preset |",
                  "| Envelopes, effects and effects order ❌ | 0 | Supplied preset |",
                  "| WAV tables, sample data and global controls ❌ | 0 | Supplied preset |", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    plot(output)


def plot(output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    rows = read(output / "curves.json")
    figure = Figure(figsize=(9, 4), layout="constrained")
    FigureCanvasAgg(figure)
    train, val = figure.subplots(1, 2)
    for arm, color in (("flat", "#2966a3"), ("factored", "#b84e34")):
        for seed, style in ((198, "-"), (733, "--")):
            series = [row for row in rows if row["arm"] == arm and row["seed"] == seed]
            updates = [row["updates"] for row in series]
            train.plot(updates, [row["training_loss"] for row in series], style, color=color)
            val.plot(updates, [row["validation_score"] for row in series], style, color=color,
                     label=f"{arm.title()} {seed}")
    for ax, title, measure in ((train, "Training loss", "Loss"), (val, "Held-out validation", "Selection score")):
        ax.set(title=title, xlabel="Optimizer updates", ylabel=measure)
        ax.grid(alpha=.25)
    val.legend(frameon=False, fontsize=8)
    figure.savefig(output / "validation-curves.png", dpi=170)
