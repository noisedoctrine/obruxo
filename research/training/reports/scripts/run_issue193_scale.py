"""Freeze and collect the three-times continuation of Issue 193."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from shutil import copyfile

import run_issue193_routing as runtime
from run_issue193_routing import Progress, audio_path, collect, read, renderer, verified_audio, write_once

from obruxo_data.hashing import canonical_sha256
from obruxo_data.midi import Performance
from obruxo_training.benchmark import MemoryMonitor

from issue193_routing_data import AMOUNT_CAP, BASE, FAMILIES, SHAPES, render_request

SEED = 19303
COUNTS = {"train": 384, "development": 48, "test": 96}
STYLES = ("held", "repeated", "legato", "arpeggio", "two-note chords")
SUPERVISED_UPDATES = 480
PREVIOUS_UPDATES = 240
CURVE_UPDATES = (0, 160, 320, 480)
POST_UPDATES = 60
POST_CURVE = (0, 20, 40, 60)
POST_ROOTS = 72
POST_RENDER_ROSTER = 90
POST_RESERVE = 30
CANDIDATES = 4
LR = .0005
STAGE_COUNT = 8


def performance(split, index, view):
    rng = Random(f"{SEED}:{split}:{index}:{view}:performance")
    first = index % len(STYLES)
    style = (first + view * (1 + index // len(STYLES) % (len(STYLES) - 1))) % len(STYLES)
    register = (index // len(FAMILIES) + 2 * view) % 3
    center = rng.randrange((38, 53, 68)[register], (52, 67, 79)[register])
    bpm = rng.randrange(76, 157)
    value = Performance(bpm=bpm)
    end = round(bpm * 8 * rng.uniform(2.65, 4.45))
    scale = end / 1920
    if style == 0:
        notes = [(center, 0, rng.randrange(1370, 1790))]
    elif style == 1:
        notes = [(center, spacing + rng.randrange(-16, 17), rng.randrange(120, 210))
                 for spacing in range(0, 1640, rng.choice((275, 320, 355)))]
    elif style == 2:
        pattern = rng.choice(((0, 2, 4, 7), (0, -2, 3, 1), (0, 5, 2, -3)))
        notes = [(center + interval, start + rng.randrange(-30, 31), rng.randrange(330, 465))
                 for start, interval in zip((0, 400, 840, 1270), pattern, strict=True)]
    elif style == 3:
        pattern = rng.choice(((0, 4, 7, 12, 7, 4), (0, 3, 7, 10, 7, 3), (0, 5, 9, 12, 9, 5)))
        notes = [(center + interval, start + rng.randrange(-26, 27), rng.randrange(125, 215))
                 for start, interval in zip((0, 250, 515, 810, 1060, 1400), pattern, strict=True)]
    else:
        notes = [(center + shift + step, start + delay, rng.randrange(420, 735))
                 for start, shift in ((0, 0), (990, rng.choice((-3, 2, 5))))
                 for step, delay in ((0, 0), (rng.choice((3, 4, 7, 9)), rng.randrange(0, 85)))]
    for note, start, duration in notes:
        onset = round(max(0, start) * scale)
        ticks = min(end - onset, max(1, round(duration * scale)))
        value.add_note(pitch=note, start_tick=onset, duration_ticks=ticks, velocity=rng.randrange(48, 115))
    value.end_tick = end
    return value.to_dict(), STYLES[style]


def patch_target(split, index):
    rng = Random(f"{SEED}:{split}:{index}:patch")
    motif = index % len(FAMILIES)
    lo, hi = ((0, 0), (1, 1), (2, 5), (2, 5), (3, 6), (6, 6))[motif]
    count = rng.randint(lo, hi)
    depth_count = rng.randint(1, min(2, count // 2)) if motif >= 4 else 0
    direct_count = count - depth_count
    destinations = sorted(rng.sample(range(AMOUNT_CAP), direct_count))
    source = rng.randrange(2)
    sources = [source] * direct_count
    if motif >= 3:
        sources = [rng.randrange(2) for _ in destinations]
        locations = rng.sample(range(direct_count), 2)
        for choice, position in enumerate(locations):
            sources[position] = choice
    routes = [[source_index, dest, rng.choice((-1, 1)) * rng.uniform(.21, .91)]
              for source_index, dest in zip(sources, destinations, strict=True)]
    for parent in rng.sample(range(direct_count), depth_count):
        routes.append([rng.randrange(2), AMOUNT_CAP + parent, rng.choice((-1, 1)) * rng.uniform(.18, .50)])
    return {"base": [rng.uniform(.06, .94) for _ in BASE],
            "lfos": [[rng.randrange(len(SHAPES)), rng.uniform(low, high), rng.random()]
                     for low, high in ((.06, .48), (.54, .96))],
            "routes": routes, "family": FAMILIES[motif]}


def new_recipes(counts):
    rows = []
    for split, count in counts.items():
        for index in range(count):
            views = [performance(split, index, view) for view in (0, 1)]
            midi, styles = map(list, zip(*views, strict=True))
            rows.append({"id": f"scale-{split}-{index:03d}", "split": split, "patch": patch_target(split, index),
                         "midi": midi, "styles": styles, "midi_ids": [canonical_sha256(view) for view in midi]})
    return rows


def variation(rows):
    evidence = {}
    for split in COUNTS:
        group = [row for row in rows if row["split"] == split]
        notes = [note for row in group for midi in row["midi"] for note in Performance.from_dict(midi).note_spans()]
        if not notes:
            continue
        evidence[split] = {
            "roots": len(group),
            "performances": len({identity for row in group for identity in row["midi_ids"]}),
            "fresh_styles": dict(Counter(style for row in group for style in row.get("styles", []))),
            "fresh_input_styles": dict(Counter(row["styles"][0] for row in group if "styles" in row)),
            "route_counts": dict(sorted(Counter(len(row["patch"]["routes"]) for row in group).items())),
            "route_graphs": len({tuple((edge[0], edge[1]) for edge in row["patch"]["routes"]) for row in group}),
            "midi_pitch": [min(note.pitch for note in notes), max(note.pitch for note in notes)],
            "velocity": [min(note.velocity for note in notes), max(note.velocity for note in notes)],
        }
    return evidence


def make_plan(source):
    previous = read(source / "dataset-plan.json")["recipes"]
    reuse = [row for row in previous if row["split"] == "train"]
    fresh = new_recipes({**COUNTS, "train": COUNTS["train"] - len(reuse)})
    rows = reuse + fresh
    midi = [identity for row in rows for identity in row["midi_ids"]]
    prior_md = {identity for row in previous for identity in row["midi_ids"]}
    fresh_md = {identity for row in fresh for identity in row["midi_ids"]}
    prior_patches = {canonical_sha256(row["patch"]) for row in previous}
    new_patches = {canonical_sha256(row["patch"]) for row in fresh}
    if len(reuse) != 128 or len(midi) != len(set(midi)) or prior_md & fresh_md or prior_patches & new_patches:
        raise ValueError("The scaled root or MIDI split aliases original evaluation data")
    if len(new_patches) != len(fresh):
        raise ValueError("New patch roots must have distinct recipes")
    return rows, reuse, fresh


def reuse_audio(source, output, rows):
    (output / "audio").mkdir(exist_ok=True)
    for row in rows:
        for view in (0, 1):
            cached = audio_path(source, row, view)
            picked = audio_path(output, row, view)
            receipt = read(cached.with_suffix(".json"))
            if receipt["provenance"]["request_id"] != render_request(row["patch"], row["midi"][view]).request_id:
                raise ValueError(f"Prior audio no longer matches its exact native request: {cached}")
            verified_audio(source, row, view)
            if not picked.with_suffix(".json").exists():
                copyfile(cached, picked)
                copyfile(cached.with_suffix(".json"), picked.with_suffix(".json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--native-site", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--phase", choices=("smoke", "collect", "all", "fit"), default="all")
    args = parser.parse_args()
    args.source, args.output = args.source.resolve(strict=True), args.output.resolve()
    if args.output == args.source or read(args.source / "status.json")["state"] != "complete":
        parser.error("the completed original run and new output must be separate")
    args.output.mkdir(parents=True, exist_ok=True)
    runtime.sys.path.append(str(args.native_site.resolve(strict=True)))
    runtime.deadline = runtime.monotonic() + 3600
    args.device = read(args.source / "experiment-plan.json")["device"]
    progress = Progress(args.output)
    progress.stage_count = STAGE_COUNT
    memory = MemoryMonitor()
    memory.start()
    try:
        if args.phase == "smoke":
            fresh = new_recipes({"train": 12})
            with renderer(args.output, args.workers) as render:
                collect(args.output, fresh, render, progress, 8)
        else:
            rows, reuse, fresh = make_plan(args.source)
            write_once(args.output / "dataset-plan.json", {"seed": SEED, "counts": COUNTS, "recipes": rows,
                       "sha256": canonical_sha256(rows), "reused_roots": len(reuse), "variation": variation(rows)})
            write_once(args.output / "experiment-plan.json", {
                "previous_updates": PREVIOUS_UPDATES, "new_updates": SUPERVISED_UPDATES,
                "supervised_learning_rate": LR, "supervised_curve": list(CURVE_UPDATES),
                "continuation_updates": POST_UPDATES, "continuation_curve": list(POST_CURVE),
                "continuation_training_roots": POST_ROOTS, "candidate_count": CANDIDATES,
                "ranking_roster": POST_RENDER_ROSTER, "ranking_reserve": POST_RESERVE,
                "selection": "max accepted native development renders, then minimum mean changed-MIDI MEL",
                "optimizer_reset": "original model weights are retained; AdamW state was not saved",
                "workers": args.workers, "device": args.device,
            })
            if args.phase != "fit":
                reuse_audio(args.source, args.output, reuse)
                with renderer(args.output, args.workers) as render:
                    collect(args.output, fresh, render, progress, 12)
            if args.phase in ("all", "fit"):
                from issue193_routing_scale_fit import compare

                compare(args, rows, progress, memory)
        progress.update(progress.total, state="complete", message=args.phase)
    except InterruptedError as error:
        progress.update(progress.done, state="stopped", message=str(error))
        raise
    except Exception as error:
        progress.failures += 1
        progress.update(progress.done, state="failed", message=str(error))
        raise
    finally:
        memory.close()


if __name__ == "__main__":
    import sys

    sys.modules.setdefault("run_issue193_scale", sys.modules[__name__])
    main()
