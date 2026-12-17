"""Train, validate and audit the larger Issue 193 cohort."""

from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from obruxo_data.hashing import canonical_sha256
from obruxo_training.trainer import atomic_torch_save

from issue193_routing_data import FAMILIES
from issue193_routing_experiment import ARMS, candidate_jobs, evaluate, features_for, fit, paired, post_fits, summary
from issue193_routing_heads import Decoder
from run_issue193_routing import read, renderer, write_json
from run_issue193_scale import (
    CANDIDATES, COUNTS, CURVE_UPDATES, LR, POST_CURVE, POST_RENDER_ROSTER, POST_RESERVE, POST_ROOTS,
    POST_UPDATES, PREVIOUS_UPDATES, SEED, SUPERVISED_UPDATES,
)

POST_ARMS = ("label-continuation", "audio-preference")


def state_path(output, name, update):
    return output / "checkpoints" / f"{name}-{update:03d}.pt"


def save_state(output, name, update, model):
    path = state_path(output, name, update)
    path.parent.mkdir(exist_ok=True)
    atomic_torch_save(path, model.state_dict())


def load_model(args, name, update, *, architecture=None):
    model = Decoder(2048, ARMS[architecture or name]).to(args.device)
    model.load_state_dict(torch.load(state_path(args.output, name, update), map_location="cpu", weights_only=True))
    return model.eval()


def supervised_states(args, features, train, development, progress):
    def checkpoint(name, update, model):
        if update in CURVE_UPDATES:
            save_state(args.output, name, update, model)

    if all(state_path(args.output, name, step).is_file() for name in ARMS for step in CURVE_UPDATES):
        progress.set("Reuse complete supervised checkpoints", len(ARMS) * SUPERVISED_UPDATES, 3)
        progress.update(progress.total)
    else:
        fit(args, features, train, development, progress, snapshot=checkpoint, updates=SUPERVISED_UPDATES,
            initial=args.source, lr=LR, seed=SEED)


def jobs_for(args, features, rows, name, update, *, architecture=None):
    model = load_model(args, name, update, architecture=architecture)
    return candidate_jobs(model, rows, features, prefix=f"{name}@{update}", count=1, device=args.device)


def score(args, rows, jobs, render, progress, stage, title, filename, *, sort_cases=True):
    path = args.output / filename
    if sort_cases:
        jobs = sorted(jobs, key=lambda item: item[1])
    digest = canonical_sha256(jobs)
    if path.exists():
        stored = read(path)
        if stored["job_sha256"] != digest or len(stored["cases"]) != len(jobs):
            raise ValueError(f"Cached scores disagree with the frozen {filename} jobs")
        progress.set(f"Reuse {title}", len(jobs), stage)
        progress.update(len(jobs))
        return stored["cases"]
    cases = evaluate(args, rows, jobs, render, progress, stage, title)
    write_json(path, {"job_sha256": digest, "cases": cases})
    return cases


def aggregate(cases):
    by_arm = defaultdict(list)
    for row in cases:
        by_arm[row["arm"]].append(row)
    return {name: summary(items) for name, items in by_arm.items()}


def choose_anchor(validated):
    def order(label):
        point = validated[label]
        return -point["native_accepted"], point["mean_mel"] if point["mean_mel"] is not None else np.inf

    label = min(validated, key=order)
    architecture, step = label.split("@")
    return architecture, int(step)


def ranking_roster(train):
    families = FAMILIES[1:]
    by_family = {name: [row for row in train if "styles" in row and row["patch"]["family"] == name] for name in families}
    roster = [row for i in range((POST_RENDER_ROSTER + POST_RESERVE) // len(families))
              for family in families for row in by_family[family][i:i+1]]
    if len(roster) != POST_RENDER_ROSTER + POST_RESERVE:
        raise ValueError("Balanced preference roster lacks fresh patch roots")
    return roster


def preferences(args, features, train, anchor, render, progress):
    roster = ranking_roster(train)
    ranked, paired_roots, groups = [], {}, defaultdict(list)
    for partition, panel in enumerate((roster[:POST_RENDER_ROSTER], roster[POST_RENDER_ROSTER:])):
        jobs = candidate_jobs(anchor, panel, features, prefix=f"reward-{partition}", count=CANDIDATES, device=args.device)
        cases = score(args, panel, jobs, render, progress, 5, "Rank legal candidates by native transfer audio",
                      f"training-candidates-{partition}.json")
        ranked.extend(cases)
        for row in cases:
            if row["mel"] is not None:
                groups[row["case"]].append(row)
        for row in panel:
            ordered = sorted(groups[row["id"]], key=lambda candidate: candidate["mel"])
            if len(ordered) >= 2 and ordered[-1]["mel"] - ordered[0]["mel"] > 1e-8:
                paired_roots[row["id"]] = (ordered[0], ordered[-1])
        if len(paired_roots) >= POST_ROOTS:
            break
    selected = [row for row in roster if row["id"] in paired_roots][:POST_ROOTS]
    if len(selected) != POST_ROOTS:
        raise RuntimeError(f"Only {len(selected)} distinct candidate preference roots were found")
    write_json(args.output / "preference-selection.json",
               {"eligible": len(paired_roots), "selected": [row["id"] for row in selected], "candidates": len(ranked)})
    return selected, paired_roots


def continuation_states(args, features, anchor, selected, pairs, progress):
    def checkpoint(name, update, model):
        if update in POST_CURVE:
            save_state(args.output, name, update, model)

    if all(state_path(args.output, name, step).is_file() for name in POST_ARMS for step in POST_CURVE[1:]):
        progress.set("Reuse complete continuation checkpoints", 2 * POST_UPDATES, 6)
        progress.update(progress.total)
        return
    _, steps = post_fits(args, anchor, features, selected, pairs, progress, snapshot=checkpoint)
    if steps != POST_UPDATES:
        raise ValueError(f"Expected {POST_UPDATES} continuation steps, got {steps}")


def test_models(args, features, test, anchor, anchor_name, anchor_step, render, progress):
    jobs = []
    for name in ARMS:
        jobs.extend(jobs_for(args, features, test, name, 0))
        jobs.extend(jobs_for(args, features, test, name, SUPERVISED_UPDATES))
    for name in POST_ARMS:
        jobs.extend(jobs_for(args, features, test, name, POST_UPDATES, architecture=anchor_name))
    anchor_label = f"{anchor_name}@{anchor_step}"
    if anchor_step not in (0, SUPERVISED_UPDATES):
        jobs.extend(candidate_jobs(anchor, test, features, prefix=anchor_label, count=1, device=args.device))
    jobs.extend(("predicted-base-no-routes", case, {**patch, "routes": []})
                for name, case, patch in list(jobs) if name == anchor_label)
    for row in test:
        jobs.append(("known-base-no-routes", row["id"], {**row["patch"], "routes": []}))
    cases = score(args, test, jobs, render, progress, 8, "Score four learned runs and matched controls on fresh test MIDI",
                  "heldout-cases.json")
    comparisons = {
        "autoregressive_720_minus_240": paired(cases, "autoregressive@480", "autoregressive@0"),
        "parallel_720_minus_240": paired(cases, "parallel@480", "parallel@0"),
        "parallel_minus_autoregressive_720": paired(cases, "parallel@480", "autoregressive@480"),
        "audio_minus_labels": paired(cases, "audio-preference@60", "label-continuation@60"),
        "labels_minus_selected_anchor": paired(cases, "label-continuation@60", anchor_label),
        "audio_minus_selected_anchor": paired(cases, "audio-preference@60", anchor_label),
        "predicted_routes_minus_no_routes": paired(cases, anchor_label, "predicted-base-no-routes"),
    }
    style = defaultdict(list)
    lookup = {row["id"]: row["styles"][0] for row in test}
    for row in cases:
        style[lookup[row["case"]]].append(row)
    return aggregate(cases), comparisons, {name: aggregate(group) for name, group in style.items()}


def compare(args, rows, progress, memory):
    start = perf_counter()
    torch.set_num_threads(2)
    train, development, test = ([row for row in rows if row["split"] == split] for split in COUNTS)
    features, digest = features_for(args, rows, progress, prior_cache=args.source / "features.pt")
    if read(args.source / "results.json")["checkpoint_sha256"] != digest:
        raise ValueError("The scaled run must retain the original frozen encoder")
    supervised_states(args, features, train, development, progress)
    with renderer(args.output, args.workers) as render:
        jobs = [job for name in ARMS for step in CURVE_UPDATES
                for job in jobs_for(args, features, development, name, step)]
        validation = aggregate(score(args, development, jobs, render, progress, 4,
                                     "Score resumed decoder checkpoints on fresh development music",
                                     "supervised-validation.json"))
        anchor_name, anchor_step = choose_anchor(validation)
        anchor = load_model(args, anchor_name, anchor_step)
        selected, pairs = preferences(args, features, train, anchor, render, progress)
        continuation_states(args, features, anchor, selected, pairs, progress)
        jobs = [job for name in POST_ARMS for step in POST_CURVE[1:]
                for job in jobs_for(args, features, development, name, step, architecture=anchor_name)]
        continuation = aggregate(score(args, development, jobs, render, progress, 7,
                                       "Measure native validation curves for both continuation objectives",
                                       "continuation-validation.json"))
        heldout, comparisons, input_styles = test_models(args, features, test, anchor, anchor_name, anchor_step,
                                                         render, progress)
    anchor_label = f"{anchor_name}@{anchor_step}"
    for name in POST_ARMS:
        continuation[f"{name}@0"] = validation[anchor_label]
    write_json(args.output / "results.json", {
        "checkpoint_sha256": digest, "counts": COUNTS, "supervised_total_updates": PREVIOUS_UPDATES + SUPERVISED_UPDATES,
        "continuation_updates": POST_UPDATES, "supervised_validation": validation, "continuation_validation": continuation,
        "selected_anchor": {"arm": anchor_name, "update": PREVIOUS_UPDATES + anchor_step, "job_label": anchor_label},
        "heldout": heldout, "paired": comparisons, "test_by_input_style": input_styles,
        "training_preferences": read(args.output / "preference-selection.json"),
        "dataset_variation": read(args.output / "dataset-plan.json")["variation"],
        "elapsed_fit_and_score_seconds": perf_counter() - start, "peak_rss_bytes": memory.peak_bytes,
    })
