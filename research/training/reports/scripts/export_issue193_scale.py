"""Save verified figures, variation counts and evidence for the three-times Issue 193 run."""

import argparse
from collections import Counter
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import mean

from export_issue193_routing import controls, pack
from run_issue193_routing import read, write_json
from issue193_routing_experiment import paired


def common_scores(case_records):
    arms = sorted({row["arm"] for row in case_records})
    scores = {arm: {row["case"]: row["mel"] for row in case_records if row["arm"] == arm and row["mel"] is not None}
              for arm in arms}
    matched = set.intersection(*(set(arm_scores) for arm_scores in scores.values()))
    return {"count": len(matched),
            "means": {arm: mean(values[key] for key in sorted(matched)) for arm, values in scores.items()}}


def audit(source):
    results = read(source / "results.json")
    plan = read(source / "experiment-plan.json")
    dataset = read(source / "dataset-plan.json")
    ledger = source / "renders.jsonl"
    reader = (ledger.open(encoding="utf-8") if ledger.is_file()
              else gzip.open(source / "renders.jsonl.gz", "rt", encoding="utf-8"))
    with reader as stream:
        records = [json.loads(line) for line in stream]
    attempts = {(row["label"], row["request_id"]) for row in records if row["event"] == "attempt"}
    outcomes = {(row["label"], row["request_id"]): row for row in records if row["event"] == "outcome"}
    if attempts != outcomes.keys():
        raise ValueError("Native render outcomes do not reconcile with the request ledger")
    parts = ("supervised-validation", "continuation-validation", "heldout-cases")
    parts += tuple(path.stem for path in sorted(source.glob("training-candidates-*.json")))
    files = {name: read(source / f"{name}.json") for name in parts}
    for name, file in files.items():
        for row in file["cases"]:
            if row["mel"] is None:
                continue
            key = (f"{row['arm']}/{row['case']}", row["request_id"])
            if outcomes[key]["status"] != "accepted":
                raise ValueError(f"Stored audio score lacks a native receipt in {name}")
    test = files["heldout-cases"]["cases"]
    for arm, arm_metrics in results["heldout"].items():
        rows = [case for case in test if case["arm"] == arm]
        mel = [case["mel"] for case in rows if case["mel"] is not None]
        if (len(rows) != dataset["counts"]["test"] or len(mel) != arm_metrics["native_accepted"]
                or not isclose(mean(mel), arm_metrics["mean_mel"], abs_tol=1e-12)):
            raise ValueError(f"Test metrics do not reconcile for {arm}")
    by_split = Counter(row["split"] for row in dataset["recipes"])
    midi = {identity for row in dataset["recipes"] for identity in row["midi_ids"]}
    if by_split != dataset["counts"] or len(midi) != 2 * sum(by_split.values()):
        raise ValueError("Authored performance counts or dataset assignments do not reconcile")
    by_arm = Counter(row["status"] for row in outcomes.values())
    source_renders = sum(key[0].startswith("source/") and row["status"] == "accepted"
                         for key, row in outcomes.items())
    expected_sources = 2 * (sum(by_split.values()) - dataset["reused_roots"])
    if source_renders != expected_sources:
        raise ValueError("Fresh source render coverage does not match the frozen plan")
    graphs = {tuple((edge[0], edge[1]) for edge in row["patch"]["routes"])
              for row in dataset["recipes"] if row["split"] == "train"}
    novel = {row["id"] for row in dataset["recipes"] if row["split"] == "test"
             and tuple((edge[0], edge[1]) for edge in row["patch"]["routes"]) not in graphs}
    routed = {}
    for arm in results["heldout"]:
        all_rows = [row for row in test if row["arm"] == arm]
        novel_mel = [row["mel"] for row in all_rows if row["case"] in novel and row["mel"] is not None]
        routed[arm] = {"novel_graph_count": len(novel_mel),
                       "novel_graph_mean_mel": mean(novel_mel) if novel_mel else None}
    checked = {"attempts": len(attempts), "outcomes": dict(by_arm), "fresh_source_renders": source_renders,
               "reused_source_renders": 2 * dataset["reused_roots"], "fresh_test_novel_graph_roots": len(novel)}
    chosen = results["selected_anchor"]
    anchor_pair = paired(test, chosen["job_label"], f"{chosen['arm']}@0")
    development = common_scores(files["supervised-validation"]["cases"] + files["continuation-validation"]["cases"])
    anchor = development["means"][results["selected_anchor"]["job_label"]]
    development["means"].update({"label-continuation@0": anchor, "audio-preference@0": anchor})
    return {"results": results, "experiment_plan": plan, "dataset_plan": dataset,
            "development_common_accepted": development, "test_common_accepted": common_scores(test),
            "selected_anchor_minus_original": anchor_pair,
            "audit": checked, "novel_graph_diagnostics": routed, "original_cases": files,
            "learning_curves": read(source / "learning-curves.json")}


def plot(path, evidence):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    results = evidence["results"]
    plan = evidence["experiment_plan"]
    choice = results["selected_anchor"]
    series = (
        (("autoregressive", "Autoregressive", "#176985"), ("parallel", "Parallel", "#996315")),
        (("label-continuation", "Continued labels", "#63833b"), ("audio-preference", "Audio preference", "#8e4d84")),
    )
    figure = Figure(figsize=(10, 4.6), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    figure.suptitle("Issue 193 · 3× run on fresh development music", x=.06, ha="left", weight="bold")
    comparable = evidence["development_common_accepted"]
    steps = (plan["supervised_curve"], plan["continuation_curve"])
    x_pos = ([plan["previous_updates"] + step for step in steps[0]], steps[1])
    headers = ("Resumed supervised training", f"Continuation from {choice['arm']} at {choice['update']}")
    for axis, lines, positions, local_steps, title in zip(
        axes, series, x_pos, steps, headers, strict=True,
    ):
        for key, label, color in lines:
            values = [1_000 * comparable["means"][f"{key}@{step}"] for step in local_steps]
            axis.plot(positions, values, color=color, label=label, linewidth=2, marker="o", markersize=4)
        axis.set(title=title, xticks=positions)
        axis.grid(axis="y", color="#e1e6ed")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="best", frameon=False)
    axes[0].set(xlabel="Total supervised updates", ylabel="Mean development MEL-log1p × 1,000 ↓")
    figure.supxlabel(f"Shared panel of {comparable['count']} development roots accepted at every checkpoint", x=.06, ha="left", fontsize=8, color="#596675")
    axes[1].set_xlabel("Additional continuation updates")
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if read(args.source / "status.json")["state"] != "complete":
        parser.error("scaled run is still active or failed")
    args.output.mkdir(parents=True, exist_ok=True)
    evidence = audit(args.source)
    plot(args.output / "native-validation-curves.png", evidence)
    pack(args.output / "evidence.json.gz", evidence)
    pack(args.output / "controls.jsonl.gz",
         [{**row, "experiment_id": "issue193_clap_routing_scaled"} for row in controls()], lines=True)
    write_json(args.output / "verification.json", evidence["audit"])


if __name__ == "__main__":
    main()
