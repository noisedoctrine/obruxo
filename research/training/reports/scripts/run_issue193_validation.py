"""Replay Issue 193 checkpoints and measure native validation for all four arms."""

import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import run_issue193_routing as runtime
from run_issue193_routing import Progress, read, renderer, write_json, write_once

import torch

from issue193_routing_data import FAMILIES
from issue193_routing_experiment import (
    ARMS, POST_ROOTS, candidate_jobs, evaluate, features_for, fit, post_fits, summary,
)
from issue193_routing_heads import Decoder

SUPERVISED_STEPS = (1, 60, 120, 180, 240)
CONTINUATION_STEPS = (0, 4, 8, 12, 16, 20)
POST_ARMS = ("label-continuation", "audio-preference")


def preferences(source, train):
    groups = {family: [row for row in train if row["patch"]["family"] == family] for family in FAMILIES}
    roster = [row for family in FAMILIES for row in groups[family][:POST_ROOTS // len(FAMILIES)]]
    candidates = defaultdict(list)
    for row in read(source / "training-candidates.json"):
        if row["mel"] is not None:
            candidates[row["case"]].append(row)
    pairs = {}
    for row in roster:
        ranked = sorted(candidates[row["id"]], key=lambda item: item["mel"])
        if len(ranked) >= 2 and ranked[-1]["mel"] - ranked[0]["mel"] > 1e-8:
            pairs[row["id"]] = (ranked[0], ranked[-1])
    return [row for row in roster if row["id"] in pairs], pairs


def compare_weights(original, replay):
    saved = torch.load(original, map_location="cpu", weights_only=True)
    current = torch.load(replay, map_location="cpu", weights_only=True)
    if saved.keys() != current.keys():
        raise ValueError(f"Checkpoint tensors disagree for {original.name}")
    maximum = max(float((saved[name] - current[name]).abs().max()) for name in saved)
    if maximum > 1e-5:
        raise ValueError(f"Replay diverged from the original {original.name}: {maximum:g}")
    return {"exact": all(torch.equal(saved[name], current[name]) for name in saved), "max_abs_diff": maximum}


def collect_checkpoints(args, features, split, original, progress):
    checkpoints = {}

    def save(name, step, model):
        schedule = SUPERVISED_STEPS if name in ARMS else CONTINUATION_STEPS
        if step in schedule:
            checkpoints[name, step] = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    supervised = fit(args, features, split["train"], split["development"], progress, snapshot=save)
    selected, examples = preferences(args.source, split["train"])
    if len(selected) != original["post_roots_used"]:
        raise ValueError("Continuation training roots differ from the original")
    _, updates = post_fits(args, supervised[original["selected"]], features, selected, examples, progress, snapshot=save)
    if updates != original["post_updates_per_arm"] or updates != CONTINUATION_STEPS[-1]:
        raise ValueError("Continuation replay budget differs from the original")
    filenames = [f"{name}-supervised.pt" for name in ARMS] + [f"{name}.pt" for name in POST_ARMS]
    checks = {name: compare_weights(args.source / name, args.output / name) for name in filenames}
    write_json(args.output / "endpoint-replay.json", checks)
    return checkpoints, checks


def make_jobs(args, features, development, original, checkpoints):
    jobs = []
    for (name, step), state in checkpoints.items():
        if name in ARMS and step == SUPERVISED_STEPS[-1]:
            continue
        architecture = name if name in ARMS else original["selected"]
        model = Decoder(next(iter(features.values())).shape[-1], ARMS[architecture]).to(args.device)
        model.load_state_dict(state)
        model.eval()
        jobs.extend(candidate_jobs(model, development, features, prefix=f"{name}@{step}", count=1, device=args.device))
    return sorted(jobs, key=lambda item: item[1])


def measure(args, rows, original, features, checkpoints, progress):
    jobs = make_jobs(args, features, rows, original, checkpoints)
    with renderer(args.output, args.workers) as render:
        fresh = evaluate(args, rows, jobs, render, progress, 7, "Render native development checkpoints",
                         reference_output=args.source)
    original_scores = read(args.source / "development.json")["cases"]
    ids = {row["id"] for row in rows}
    replayed = defaultdict(list)
    for row in fresh:
        name, step = row["arm"].rsplit("@", 1)
        replayed[name, int(step)].append(row)
    trajectories = {}
    for name in (*ARMS, *POST_ARMS):
        supervised = name in ARMS
        curve = []
        for step in SUPERVISED_STEPS if supervised else CONTINUATION_STEPS:
            reused = step == (SUPERVISED_STEPS[-1] if supervised else 0)
            from_name = name if supervised else original["selected"]
            cases = [row for row in original_scores if row["arm"] == from_name] if reused else replayed[name, step]
            if {row["case"] for row in cases} != ids or any(row["split"] != "development" for row in cases):
                raise ValueError(f"{name} at {step} has inconsistent development cases")
            curve.append({"update": step, "same_original_run": reused, "metrics": summary(cases), "cases": cases})
        trajectories[name] = curve
    return trajectories, len(jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--native-site", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    args.source, args.output = args.source.resolve(strict=True), args.output.resolve()
    if args.output == args.source:
        parser.error("validation output must be separate from the frozen original run")
    args.output.mkdir(parents=True, exist_ok=True)
    runtime.deadline = runtime.monotonic() + 1200
    runtime.sys.path.append(str(args.native_site.resolve(strict=True)))
    progress = Progress(args.output)
    progress.stage_count = 7
    original = read(args.source / "results.json")
    if read(args.source / "status.json")["state"] != "complete":
        raise ValueError("The original experiment is incomplete")
    args.device = original["plan"]["device"]
    torch.set_num_threads(2)
    rows = read(args.source / "dataset-plan.json")["recipes"]
    split = {name: [row for row in rows if row["split"] == name] for name in ("train", "development")}
    plan = {"development_ids": [row["id"] for row in split["development"]],
            "supervised_updates": list(SUPERVISED_STEPS), "continuation_updates": list(CONTINUATION_STEPS),
            "max_new_renders": 432, "test_used": False, "original_selected": original["selected"]}
    write_once(args.output / "validation-plan.json", plan)
    try:
        feature_arguments = SimpleNamespace(output=args.source, checkpoint_root=args.checkpoint_root, device=args.device)
        features, digest = features_for(feature_arguments, rows, progress)
        if digest != original["checkpoint_sha256"]:
            raise ValueError("CLAP checkpoint differs from the original")
        snapshots, checks = collect_checkpoints(args, features, split, original, progress)
        curves, attempts = measure(args, split["development"], original, features, snapshots, progress)
        if attempts != plan["max_new_renders"]:
            raise ValueError("Native render count does not match the frozen schedule")
        write_json(args.output / "validation-native-curves.json",
                   {"plan": plan, "curves": curves, "endpoint_replay": checks, "new_render_attempts": attempts})
        progress.update(progress.total, state="complete", message="All four development curves scored")
    except Exception as error:
        progress.failures += 1
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    main()
