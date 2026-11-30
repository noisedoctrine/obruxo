"""Verify and publish compact Issue 174 evidence from the completed local runs."""

import argparse
from collections import Counter
import csv
import gzip
import json
from math import isclose
from pathlib import Path
from shutil import copyfile
from statistics import mean


LABELS = {"cir_ast": "CIR", "clap_music": "CLAP", "vital_jepa_v7": "Vital JEPA V7", "same_s": "SAME-S", "same_l": "SAME-L",
          "beats_iter3_plus": "BEATs", "muq_audio": "MuQ", "encodec_24khz": "EnCodec"}
COLORS = dict(zip(LABELS, ("#005ea8", "#bd5000", "#087659", "#8c3cad", "#936432", "#c13460", "#494c92", "#118aaa"), strict=True))
MARKERS = {"MLP": "o", "Transformer": "s", "Conformer": "^"}
REFERENCE = "clap_music-MLP"
STAGES = {"scaled": "issue174-inverse-10x-20261130", "same": "issue174-same-10x-20261130",
          "extra": "issue174-beats-muq-encodec-20261201"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_gzip(path, content):
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as stream:
        stream.write(content.encode("utf-8"))


def compact(document):
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)


def cases_from(folder, name):
    rows = [read(path) for path in sorted((folder / name).glob("*.json"))]
    if len({row["case"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate case IDs in {folder.name}/{name}")
    return {row["case"]: row for row in rows}


def combine_cases(runs, name, count):
    combined = {}
    for run in runs.values():
        cases = cases_from(run, name)
        if len(cases) != count or (combined and combined.keys() != cases.keys()):
            raise ValueError(f"Case coverage differs in {run.name}/{name}")
        for key, row in cases.items():
            if key not in combined:
                combined[key] = row
                continue
            prior = combined[key]
            if (any(prior[k] != row[k] for k in row if k != "scores") or prior["scores"].keys() & row["scores"].keys()):
                raise ValueError(f"Incompatible source or repeated arm for {key}")
            prior["scores"].update(row["scores"])
    return list(combined.values())


def is_same(a, b):
    return isclose(a, b, rel_tol=1e-12, abs_tol=1e-14)


def verify(selection, summary, dev, tests):
    arms = {f"{name}-{head}" for name in LABELS for head in MARKERS}
    if selection.keys() != arms:
        raise ValueError("Incomplete set of 24 selected heads")
    for arm, result in selection.items():
        epochs = result["checkpoints"]
        for epoch, record in epochs.items():
            scores = [row["scores"][f"{arm}@{epoch}"] for row in dev]
            if (record["valid"] != 24 or any(score["status"] != "accepted" for score in scores)
                    or not is_same(mean(score["mel_log1p"] for score in scores), record["mean_mel_log1p"])):
                raise ValueError(f"Development score does not match the native render cases: {arm}@{epoch}")
        if str(result["selected_epoch"]) != min(epochs, key=lambda ep: epochs[ep]["mean_mel_log1p"]):
            raise ValueError(f"Checkpoint does not minimize native development error: {arm}")
    for condition, rows in tests.items():
        for role, metrics in summary[condition]["means"].items():
            subset = [row for row in rows if row["role"] == role]
            if len({row["root"] for row in subset}) != len(subset) or len(subset) != 60:
                raise ValueError(f"Expected 60 matched roots in {condition}/{role}")
            for metric, expected in metrics.items():
                if expected.keys() != arms | {"nearest-clap", "template"}:
                    raise ValueError("Test arm set changed")
                for arm, value in expected.items():
                    scores = [row["scores"][arm] for row in subset]
                    if any(score["status"] != "accepted" for score in scores) or not is_same(mean(score[metric] for score in scores), value):
                        raise ValueError(f"Test score differs from case data: {condition}/{role}/{metric}/{arm}")


def pairwise(summary, first, second):
    pairs = summary["wav"]["paired"]["transfer"]["mel_log1p"]
    key = f"{first} minus {second}"
    if key in pairs:
        row = pairs[key]
        return row["mean"], *row["interval"]
    row = pairs[f"{second} minus {first}"]
    lo, hi = row["interval"]
    return -row["mean"], -hi, -lo


def plot_mel(out, summary):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    results = summary["wav"]["means"]["transfer"]["mel_log1p"]
    arms = sorted((arm for arm in results if arm not in {"template", "nearest-clap"}), key=results.get)
    fig, ax = plt.subplots(figsize=(9, 8.8), layout="constrained")
    for position, arm in enumerate(arms):
        encoder, head = arm.split("-")
        estimate, low, high = (0, 0, 0) if arm == REFERENCE else pairwise(summary, arm, REFERENCE)
        color = COLORS[encoder]
        ax.hlines(position, low * 1_000, high * 1_000, color=color, linewidth=1.6)
        ax.scatter(estimate * 1_000, position, marker=MARKERS[head], color=color, s=36, zorder=3)
    ax.axvline(0, linestyle="--", color="#5e6c77", linewidth=1, zorder=1)
    ax.set_yticks(range(len(arms)), [f"{LABELS[arm.split('-')[0]]} + {arm.split('-')[1]}" for arm in arms])
    ax.invert_yaxis()
    ax.set_xlabel("Native MEL-log1p difference from CLAP + MLP (× 10⁻³)")
    ax.set_title("Changed-MIDI reconstruction from WAV input", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#e7edf0", linewidth=.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(out / "heldout-native-mel.png", dpi=160)
    plt.close(fig)


def control_inventory(output, dataset_plan):
    source = Path(__file__).resolve().parents[1] / "data/issue172_surrogate_control_scope.jsonl.gz"
    with gzip.open(source, "rt", encoding="utf-8") as handle:
        old = [json.loads(line) for line in handle]
    codec = dataset_plan["plan"]["codec"]
    continuous = {row["name"]: row for row in codec["continuous"]}
    discrete = {row["name"]: row["values"] for row in codec["categorical"]}
    rows = []
    for row in old:
        if row["variant"] != "basic":
            continue
        key = row["control_key"]
        row.pop("model_input_width", None)
        row.update(experiment_id="issue174_frozen_encoder_inverse", variant="shared_basic_codec", head_outputs=0)
        if key in continuous:
            limits = continuous[key]
            row.update(minimum=limits["minimum"], maximum=limits["maximum"], default_value=limits["inactive_default"],
                       head_outputs=1, output_type="normalized_continuous", training_signal="masked MSE on authored labels",
                       gradient_path="parameter loss to readout through sigmoid", update_method="shared head training")
        elif key in discrete:
            options = discrete[key]
            row.update(choices=options, head_outputs=len(options), output_type="categorical_logits_argmax",
                       training_signal="cross-entropy on authored labels", gradient_path="parameter loss to readout logits",
                       update_method="shared head training")
        else:
            row.update(training_signal="none", gradient_path="none", update_method="fixed reviewed template")
            if key in {*(f"osc_{i}_random_phase" for i in range(1, 4)), "sample_random_phase"}:
                row.update(render_override=0, fixed_reason="fixed phase in native evaluation renderer")
        rows.append(row)
    if len(rows) != 979 or sum(row["changeable"] for row in rows) != 11 or sum(row["head_outputs"] for row in rows) != 14:
        raise ValueError("Control inventory disagrees with the patch codec")
    write_gzip(output / "controls.jsonl.gz", "\n".join(map(compact, rows)) + "\n")


def export(source, output):
    root = source / "research/training/outputs"
    runs = {key: root / name for key, name in STAGES.items()}
    final = runs["extra"]
    if any(read(path / "status.json")["state"] != "complete" for path in runs.values()):
        raise ValueError("All three native runs must be complete")
    selection, summary, fits = (read(final / name) for name in ("selection.json", "summary.json", "fits.json"))
    dev = combine_cases(runs, "development-selection", 24)
    tests = {key: combine_cases(runs, "test-" + key, 120) for key in ("wav", "mp3")}
    verify(selection, summary, dev, tests)
    output.mkdir(parents=True, exist_ok=True)
    dataset = root / "issue174-offline-10x-20261130"
    dataset_plan = read(dataset / "plan.json")
    plan_rows = dataset_plan["plan"]["rows"]
    train = [row for row in plan_rows if row["split"] == "train"]
    if len({row["state_id"] for row in train}) != 960 or Counter(row["format"] for row in train) != {"wav": 960, "320": 576, "256": 192, "128": 192}:
        raise ValueError("Training corpus differs from the reported format mix")

    def sanitize(value):
        if isinstance(value, dict):
            return {key: sanitize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        if isinstance(value, str) and Path(value).is_absolute():
            return Path(value).name
        return value

    write_gzip(output / "cases.json.gz", compact({"development": dev, **tests}) + "\n")
    write_gzip(output / "metrics.json.gz", compact({"selection": selection, "summary": summary, "fits": fits}) + "\n")
    write_gzip(output / "plans.json.gz", compact({"dataset": dataset_plan, "dataset_summary": read(dataset / "summary.json"),
               "runs": {key: sanitize(read(path / "plan.json")) for key, path in runs.items()}}) + "\n")
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("arm", "encoder", "head", "chosen_pass", "validation_transfer_mel", "wav_reference_mel", "wav_transfer_mel",
                         "mp3_transfer_mel", "wav_transfer_mrstft", "wav_transfer_gain_matched_mrstft", "trainable_parameters",
                         "fit_seconds", "median_encoder_ms", "wav_minus_clap_mlp_mel", "paired_ci_low", "paired_ci_high"))
        clean, mp3 = (summary[key]["means"] for key in ("wav", "mp3"))
        for arm in sorted(fits, key=clean["transfer"]["mel_log1p"].get):
            encoder, head = arm.split("-")
            epoch = selection[arm]["selected_epoch"]
            fit = fits[arm]
            writer.writerow((arm, LABELS[encoder], head, epoch, selection[arm]["checkpoints"][str(epoch)]["mean_mel_log1p"],
                             clean["reference"]["mel_log1p"][arm], clean["transfer"]["mel_log1p"][arm], mp3["transfer"]["mel_log1p"][arm],
                             clean["transfer"]["mrstft"][arm], clean["transfer"]["gain_matched_mrstft"][arm], fit["parameters"],
                             fit["fit_seconds"], fit["median_encode_ms"], *([0, 0, 0] if arm == REFERENCE else pairwise(summary, arm, REFERENCE))))
    control_inventory(output, dataset_plan)
    plot_mel(output, summary)
    copyfile(final / "validation-native-mel.png", output / "validation-native-mel.png")
    from summarize_issue174_inverse import plot_transfer_comparison

    clean = summary["wav"]["means"]["transfer"]
    arms = set(selection)
    metrics = {metric: {arm: value for arm, value in scores.items() if arm in arms} for metric, scores in clean.items()}
    if not plot_transfer_comparison(output, {"transfer": metrics}, filename="test-mrstft-scatter-learned-models.png",
                                    labels=LABELS, colors=COLORS):
        raise ValueError("No learned model points are available for the scatterplot")
    plot_transfer_comparison(output, {"transfer": metrics}, filename="test-mel-vs-mrstft.png", labels=LABELS, colors=COLORS,
                             x_metric="mel_log1p", y_metric="mrstft")
    rescore = root / "issue174-mel-rescore-20261201"
    if read(rescore / "status.json")["state"] != "complete":
        raise ValueError("The gain-matched MEL rescore has not completed")
    rescored = [read(path) for path in sorted((rescore / "cases").glob("*.json"))]
    original = {row["case"]: row for row in tests["wav"] if row["role"] == "transfer"}
    if len(rescored) != 60 or {row["case"] for row in rescored} != original.keys():
        raise ValueError("MEL rescore does not cover the matched test cases")
    for row in rescored:
        prior = original[row["case"]]
        if row["root"] != prior["root"] or row["scores"].keys() != arms:
            raise ValueError(f"MEL rescore case identity differs: {row['case']}")
        for arm, score in row["scores"].items():
            if not is_same(score["original_mel_log1p"], prior["scores"][arm]["mel_log1p"]):
                raise ValueError(f"MEL rescore references the wrong original score: {row['case']} {arm}")
    mel = {metric: {arm: mean(row["scores"][arm][metric] for row in rescored) for arm in arms}
           for metric in ("mel_log1p", "gain_matched_mel_log1p")}
    saved = read(rescore / "summary.json")
    if any(not is_same(value, saved["arms"][arm][metric]) for metric, values in mel.items() for arm, value in values.items()):
        raise ValueError("MEL rescore means differ from per-case scores")
    write_gzip(output / "mel-rescore.json.gz", compact({"summary": saved, "cases": rescored}) + "\n")
    plot_transfer_comparison(output, {"transfer": mel}, filename="test-mel-original-vs-gain-matched.png",
                             labels=LABELS, colors=COLORS, x_metric="mel_log1p", y_metric="gain_matched_mel_log1p")
    print(f"Verified 120 native development checkpoint scores and 24 held-out arms in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source.resolve(strict=True), args.output.resolve())
