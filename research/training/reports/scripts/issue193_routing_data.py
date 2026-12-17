"""Authored split and deterministic native codec for the Issue 193 routing pilot."""

from functools import lru_cache
from random import Random

import numpy as np

from obruxo_data.hashing import canonical_sha256
from obruxo_data.midi import Performance
from obruxo_data.render.base import FULL_PRESET_RENDERER_ID, RenderRequest
from obruxo_data.vital.full_contract import FullPresetContract
from obruxo_training.reproducibility import FULL_PHASE_CONTROL

SEED = 193
COUNTS = {"train": 128, "development": 24, "test": 32}
SLOTS = (1, 8, 16, 24, 40, 63)
DESTINATIONS = ("osc_1_level", "osc_1_pan", "osc_1_tune", "filter_1_cutoff", "filter_1_resonance")
SOURCES = ("lfo_1", "lfo_2")
BASE = (("osc_1_level", .13, .32), ("filter_1_cutoff", 65., 93.), ("env_1_attack", .20, .79))
SHAPES = (
    ("Triangle", (0., 1., .5, 0., 1., 1.)),
    ("Falling ramp", (0., 1., .96, 0., 1., 1.)),
    ("Pulse", (0., 1., .30, 1., .34, 0., .96, 0., 1., 1.)),
)
FAMILIES = ("none", "one", "shared", "dual", "indexed", "six")
ROUTES = (0, 1, 3, 4, 4, 6)
AMOUNT_LIMITS = (.39, .31, .11, .34, .26)
AMOUNT_CAP = len(DESTINATIONS)
RATE = 44_100


def performance(split, index, view):
    rng = Random(f"{SEED}:{split}:{index}:{view}:midi")
    split_id = tuple(COUNTS).index(split)
    value = Performance(bpm=(96, 112, 128)[index % 3] + split_id * 2)
    pitch = rng.randrange(43, 73)
    if view == 0:
        notes = ((pitch, 0, rng.randrange(1510, 1750)),)
    elif index % 3 == 0:
        notes = tuple((pitch + d, start, rng.randrange(330, 490))
                      for d, start in zip((0, 5, -2), (0, 510, 1090), strict=True))
    elif index % 3 == 1:
        notes = ((pitch + 4, 0, rng.randrange(1290, 1600)),
                 (pitch + 11, 330, rng.randrange(740, 1040)))
    else:
        notes = tuple((pitch + d, start, rng.randrange(150, 245))
                      for d, start in zip((0, 7, 3, 5, 0), (0, 315, 640, 960, 1310), strict=True))
    for note, start, duration in notes:
        value.add_note(pitch=note, velocity=rng.randrange(67, 108), start_tick=start, duration_ticks=duration)
    value.end_tick = 1920
    return value.to_dict()


def target(split, index):
    rng = Random(f"{SEED}:{split}:{index}:patch")
    family = index % len(FAMILIES)
    count = ROUTES[family]
    base = [rng.uniform(.06, .94) for _ in BASE]
    lfos = [[rng.randrange(len(SHAPES)), rng.uniform(.08, .48), rng.uniform(0., .22)],
            [rng.randrange(len(SHAPES)), rng.uniform(.54, .95), rng.uniform(0., .22)]]
    indexed = int(family >= 4)
    destinations = sorted(rng.sample(range(len(DESTINATIONS)), count - indexed))
    source_order = [0] * len(destinations)
    if family >= 3:
        source_order[1] = 1
        for pos in range(2, len(source_order)):
            source_order[pos] = rng.randrange(2)
    rows = [[source, destination, rng.choice((-1, 1)) * rng.uniform(.30, .85)]
            for source, destination in zip(source_order, destinations, strict=True)]
    if indexed:
        rows.append([rng.randrange(2), AMOUNT_CAP + rng.randrange(len(rows)), rng.uniform(.16, .48)])
    return {"base": base, "lfos": lfos, "routes": rows, "family": FAMILIES[family]}


def plan(counts):
    rows = []
    for split, count in counts.items():
        for index in range(count):
            patch = target(split, index)
            views = [performance(split, index, view) for view in range(2)]
            rows.append({"id": f"{split}-{index:03d}", "split": split, "patch": patch, "midi": views,
                         "midi_ids": [canonical_sha256(view) for view in views]})
    midi_ids = [identity for row in rows for identity in row["midi_ids"]]
    if len(midi_ids) != len(set(midi_ids)):
        raise ValueError("generated MIDI identities overlap")
    if len(rows) != len({canonical_sha256(row["patch"]) for row in rows}):
        raise ValueError("generated patch identities overlap")
    return rows


@lru_cache(maxsize=1)
def schema():
    return FullPresetContract()


def decode(patch):
    document = schema().template()
    settings = document["settings"]
    settings.update(FULL_PHASE_CONTROL)
    settings.update(volume=2900., osc_1_destination=0., filter_1_on=1., filter_1_mix=1.,
                    filter_1_resonance=.30, env_1_sustain=.80, env_1_release=.55)
    for spec, fraction in zip(BASE, patch["base"], strict=True):
        key, lower, upper = spec
        settings[key] = lower + (upper - lower) * fraction
    for index, (shape, rate, phase) in enumerate(patch["lfos"], 1):
        name, points = SHAPES[shape]
        count = len(points) // 2
        settings["lfos"][index - 1] = {"name": name, "num_points": count, "points": np.asarray(points, dtype=np.float32).tolist(),
                                      "powers": [0.] * count, "smooth": False}
        settings.update({f"lfo_{index}_sync": 0., f"lfo_{index}_sync_type": 0.,
                         f"lfo_{index}_frequency": round((-.75 + 3.0 * rate) * 4) / 4, f"lfo_{index}_phase": phase})
    # Keep native slot IDs stable when a route points to an earlier route.
    seen_direct = set()
    for index, (source, destination, amount) in enumerate(patch["routes"]):
        slot = SLOTS[index]
        if destination < AMOUNT_CAP:
            name = DESTINATIONS[destination]
            level = amount * AMOUNT_LIMITS[destination]
            seen_direct.add(index)
        else:
            parent = destination - AMOUNT_CAP
            if parent not in seen_direct:
                raise ValueError("route depth must address an earlier direct route")
            name = f"modulation_{SLOTS[parent]}_amount"
            level = amount * .16
        settings["modulations"][slot - 1] = {"source": SOURCES[source], "destination": name}
        settings[f"modulation_{slot}_amount"] = level
    for key in schema().scalar_names:
        settings[key] = float(np.float32(settings[key]))
    schema().validate(document).require_valid()
    return document


def render_request(patch, midi):
    from obruxo_data.hashing import canonical_json

    return RenderRequest(preset_json=canonical_json(decode(patch)), performance=Performance.from_dict(midi),
                         renderer_id=FULL_PRESET_RENDERER_ID, tail_seconds=.35)
