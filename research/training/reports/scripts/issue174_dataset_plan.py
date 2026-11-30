"""Freeze the patch, performance, and encoding schedule for the offline dataset."""

from collections import Counter, defaultdict
from itertools import product

import numpy as np

from obruxo_data.hashing import canonical_sha256
from obruxo_data.midi import Performance
from obruxo_training.codec import PilotTarget
from obruxo_training.performances import CAPABILITIES, initial_bank
from obruxo_training.pilot import seeded_random


CATEGORIES = tuple(product(range(3), range(2)))
ROOTS = {"train": 960, "validation": 60, "test": 60}
BANK_SIZES = {"train": 96, "validation": 12, "test": 12}
FORMATS = {"wav": 960, "320": 576, "256": 192, "128": 192}
SEED = 17410


def spanning_roots(available, retained, codec, count, salt):
    rows = sorted(available, key=lambda row: canonical_sha256((SEED, salt, row["state_id"])))
    mask = codec.continuous_mask(PilotTarget.from_dict(rows[0]["target"]))
    values = np.array([row["target"]["continuous"] for row in rows])[:, mask]
    distances = np.full(len(rows), np.inf)

    def update(point):
        np.minimum(distances, ((values - point) ** 2).sum(axis=1), out=distances)

    for row in retained:
        update(np.array(row["target"]["continuous"])[list(mask)])
    if len(rows) < count:
        raise ValueError(f"insufficient eligible patch roots for {salt}")
    chosen = []
    for _ in range(count):
        index = int(distances.argmax())
        chosen.append(rows[index])
        update(values[index])
        distances[index] = -1
    seeded_random(SEED, salt, "assignments").shuffle(chosen)
    return chosen


def performance_for(split, bank, index, attempt):
    rng = seeded_random(SEED, split, bank, index, attempt)
    register = index % 3
    base = rng.choice(range((36, 51, 66)[register], (48, 63, 77)[register]))
    offset = {"train": 0, "validation": 1, "test": 2}[split]
    bpm = rng.choice((86, 102, 118, 136, 152)) + offset * 2
    velocity = rng.choice((58, 73, 88, 103, 115))
    choose_spacing = (0, 18, 36)[offset]
    if bank == "probe":
        if (index // 3) % 2 == 0:
            style = "held note"
            notes = [(base, 0, rng.choice((1080, 1320, 1560)) + choose_spacing)]
        else:
            style = "repeated notes"
            notes = [(base, start, rng.choice((108, 156, 192)))
                     for start in (0, 300 + choose_spacing, 660, 990 + choose_spacing)]
    else:
        mode = (index // 3) % 4
        style = ("staccato melody", "legato melody", "syncopated arpeggio", "chord change")[mode]
        intervals = ((0, 3, 7, 2, 5), (0, 5, 2, 9, 4), (0, 2, 7, 5, 3))[offset]
        if mode < 2:
            starts = (0, 288 + choose_spacing, 564, 850 + choose_spacing, 1220)
            notes = [(base + pitch, start, rng.choice((108, 144, 192) if mode == 0 else (360, 420, 500)))
                     for pitch, start in zip(intervals, starts, strict=True)]
        elif mode == 2:
            starts = (0, 180 + choose_spacing, 535, 720 + choose_spacing, 1100)
            notes = [(base + pitch, start, rng.choice((220, 315, 455)))
                     for pitch, start in zip(intervals, starts, strict=True)]
        else:
            first = ((0, 3, 7), (0, 5, 7), (0, 3, 8))[offset]
            second = ((2, 5, 9), (3, 7, 10), (2, 7, 11))[offset]
            notes = [(base + pitch, start + voice * (12 + choose_spacing), rng.choice((480, 540, 600)))
                     for start, chord in ((0, first), (810, second)) for voice, pitch in enumerate(chord)]
    performance = Performance(bpm=bpm)
    for n, (pitch, onset, duration) in enumerate(notes):
        strength = max(35, min(123, velocity + (0 if n == 0 else rng.choice((-17, -9, 9, 17)))))
        performance.add_note(pitch=pitch, velocity=strength, start_tick=onset, duration_ticks=duration)
    performance.end_tick += 120
    performance.validate(CAPABILITIES).require_valid()
    value = performance.to_dict()
    return {"midi_id": canonical_sha256(value), "performance": value, "style": style,
            "bank": bank, "register": register}


def formats_for_group(split, category):
    group_size = ROOTS[split] // len(CATEGORIES)
    rates = ["320"] * (group_size * 6 // 10) + ["256"] * (group_size * 2 // 10) + ["128"] * (group_size * 2 // 10)
    rng = seeded_random(SEED, split, category, "formats")
    rng.shuffle(rates)
    compressed_views = ["probe"] * (group_size // 2) + ["phrase"] * (group_size // 2)
    rng.shuffle(compressed_views)
    return zip(rates, compressed_views, strict=True)


def make_plan(codec, pool_document, reservation, old_pool, pilot, earlier):
    pool = pool_document["pool"]
    if canonical_sha256(pool) != pool_document["pool_id"] or pool["codec"] != codec.to_dict():
        raise ValueError("authored pool identity or basic codec differs")
    if pilot["codec"] != codec.to_dict() or pilot["pool"] != pool_document["pool_id"] or pilot["reservation"] != reservation["reservation_id"]:
        raise ValueError("pilot corpus contract differs")
    reserved = {row["lineage_id"] for row in reservation["cases"]}
    earlier_validation = {row["state_id"] for row in earlier["plan"]["stages"]["basic"]["cases"]}
    earlier_test = {row["state_id"] for row in old_pool["pool"]["splits"]["assignments"] if row["split"] == "test"}
    assignments = {row["state_id"]: row for row in pool["splits"]["assignments"]}
    targets = {row["state_id"]: row["target"] for row in pool["entries"]}
    legacy = defaultdict(list)
    for row in pilot["train"]:
        state = row["state_id"]
        if state in reserved or assignments[state]["split"] != "train" or row["target"] != targets[state]:
            raise ValueError("pilot source no longer belongs to the training cohort")
        legacy[state].append(row)
    if len(legacy) != 96 or any(len(pair) != 2 for pair in legacy.values()):
        raise ValueError("expected two retained views for each of the 96 pilot roots")
    excluded_roots = reserved | earlier_validation | earlier_test | legacy.keys()

    excluded_midi = {canonical_sha256(row["performance"]) for row in reservation["performances"]}
    excluded_midi.update(row.performance_id for row in initial_bank())
    for variants in earlier["plan"]["midi"].values():
        excluded_midi.update(row["midi_id"] for style in variants for row in style)
    banks = {}
    for split, size in BANK_SIZES.items():
        banks[split] = {}
        for bank in ("probe", "phrase"):
            bank_rows = []
            for index in range(size):
                for attempt in range(256):
                    row = performance_for(split, bank, index, attempt)
                    if row["midi_id"] not in excluded_midi:
                        excluded_midi.add(row["midi_id"])
                        bank_rows.append(row)
                        break
                else:
                    raise ValueError(f"could not find an unused {split} {bank} performance for slot {index}")
            banks[split][bank] = bank_rows

    rows = []
    for split, root_count in ROOTS.items():
        per_category = root_count // len(CATEGORIES)
        for category_index, category in enumerate(CATEGORIES):
            retained = [pair for pair in legacy.values() if tuple(pair[0]["target"]["categorical"]) == category] if split == "train" else []
            candidates = [row for row in pool["entries"] if assignments[row["state_id"]]["split"] == split
                          and assignments[row["state_id"]]["lineage_id"] == row["state_id"]
                          and row["state_id"] not in excluded_roots
                          and tuple(row["target"]["categorical"]) == category]
            selected = spanning_roots(candidates, [pair[0] for pair in retained], codec,
                                      per_category - len(retained), (split, category))
            groups = [*retained, *(None for _ in selected)]
            for i, (pair, (rate, compressed_view)) in enumerate(zip(groups, formats_for_group(split, category), strict=True)):
                if pair is not None:
                    rng = seeded_random(SEED, pair[0]["state_id"], "pilot-view")
                    views = dict(zip(("probe", "phrase"), rng.sample(pair, 2), strict=True))
                    root = pair[0]
                else:
                    j = i - len(retained)
                    root = selected[j]
                    index = j * len(CATEGORIES) + category_index
                    size = BANK_SIZES[split]
                    # Interleave groups inside each MIDI bank and shift their residues across rounds.
                    probe = (index + index // size) % size
                    phrase = (index * (13 if split == "train" else 5) + index // size + 7) % size
                    views = {"probe": banks[split]["probe"][probe], "phrase": banks[split]["phrase"][phrase]}
                for bank, performance in views.items():
                    row = {"id": f"{split}-{category_index}-{i:03d}-{bank}", "split": split, "state_id": root["state_id"],
                           "target": root["target"], "category": list(category), "view": "pilot" if pair else bank,
                           "midi_id": performance["midi_id"], "performance": performance["performance"],
                           "style": performance.get("style", "pilot-bank"), "register": performance.get("register"),
                           "pilot_pair_id": performance["pair_id"] if pair else None,
                           "format": rate if split == "train" and compressed_view == bank else "wav",
                           "stress_format": rate if split != "train" and compressed_view == bank else None}
                    rows.append(row)
    if Counter(row["format"] for row in rows if row["split"] == "train") != FORMATS:
        raise ValueError("training formats differ from requested quotas")
    return {"seed": SEED, "pool_id": pool_document["pool_id"], "reservation_id": reservation["reservation_id"],
            "codec": codec.to_dict(), "rows": rows}
