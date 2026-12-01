"""Corpus admission and train-only MIDI and routing variation for Issue 193."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from random import Random
import re

import numpy as np

from obruxo_data.hashing import canonical_json, canonical_sha256
from obruxo_data.midi import Performance
from obruxo_data.render.base import FULL_CORPUS_RENDERER_ID, RenderRequest
from obruxo_data.render.corpus_inputs import prepare_native_corpus
from obruxo_data.vital.full_contract import FullPresetContract
from obruxo_training.reproducibility import FULL_PHASE_CONTROL

DEST = ("osc_1_level", "osc_1_pan", "osc_1_tune", "filter_1_cutoff", "filter_1_resonance")
LIMIT = (.39, .31, .11, .34, .26)
SOURCES = 8
DIRECT = SOURCES * len(DEST)
EDGES = DIRECT * (SOURCES + 1)
CAP = 6
RATE = 44_100
SEED = 193
ROUTE_DEST = re.compile(r"modulation_(\d+)_amount\Z")
SOURCE = re.compile(r"lfo_([1-8])\Z")


@lru_cache(maxsize=1)
def schema():
    return FullPresetContract(renderer_id=FULL_CORPUS_RENDERER_ID)


def source(edge):
    return edge // len(DEST) if edge < DIRECT else (edge - DIRECT) // DIRECT


def parent(edge):
    return None if edge < DIRECT else (edge - DIRECT) % DIRECT


def encode(document):
    settings = document["settings"]
    live = {}
    for slot, route in enumerate(settings["modulations"], 1):
        amount = settings.get(f"modulation_{slot}_amount", 0)
        if not (route["source"] and route["destination"] and amount) or settings.get(f"modulation_{slot}_bypass"):
            continue
        origin = SOURCE.fullmatch(route["source"])
        if origin is None:
            raise ValueError("source")
        mapping = route.get("line_mapping")
        if mapping and (mapping["points"] != [0, 0, 1, 1] or any(mapping["powers"]) or mapping["smooth"]):
            raise ValueError("mapping")
        if any(settings.get(f"modulation_{slot}_{key}", 0) for key in ("stereo", "bipolar", "power")):
            raise ValueError("mode")
        live[slot] = (int(origin[1]) - 1, route["destination"], amount)
    if len(live) > CAP or len({origin for origin, _, _ in live.values()}) > 2:
        raise ValueError("capacity")
    direct = {slot: origin * len(DEST) + DEST.index(dest)
              for slot, (origin, dest, _) in live.items() if dest in DEST}
    graph = {}
    for slot, (origin, dest, amount) in live.items():
        if slot in direct:
            edge, limit = direct[slot], LIMIT[DEST.index(dest)]
        else:
            match = ROUTE_DEST.fullmatch(dest)
            if match is None or int(match[1]) not in direct:
                raise ValueError("destination")
            edge, limit = DIRECT + origin * DIRECT + direct[int(match[1])], .16
        if abs(amount) > limit + 1e-7 or edge in graph:
            raise ValueError("depth or duplicate")
        graph[edge] = min(1., max(-1., amount / limit))
    return dict(sorted(graph.items()))


def strip(document):
    stripped = deepcopy(document)
    settings = stripped["settings"]
    initial = schema().template()["settings"]
    settings["modulations"] = deepcopy(initial["modulations"])
    for key, value in initial.items():
        if key.startswith("modulation_"):
            settings[key] = value
    return stripped


def insert(document, graph):
    restored = deepcopy(document)
    settings = restored["settings"]
    slots = {edge: index for index, edge in enumerate(sorted(graph), 1)}
    for edge, slot in slots.items():
        if edge < DIRECT:
            dest_index = edge % len(DEST)
            dest, limit = DEST[dest_index], LIMIT[dest_index]
        else:
            dest, limit = f"modulation_{slots[parent(edge)]}_amount", .16
        settings["modulations"][slot - 1] = {"source": f"lfo_{source(edge) + 1}", "destination": dest}
        settings[f"modulation_{slot}_amount"] = float(np.float32(limit * graph[edge]))
    return restored


def scan(corpus, progress):
    paths = sorted(corpus.rglob("*.vital"))
    progress.set("Screen corpus routing and native contract", len(paths), 1)
    candidates, counts, seen = [], Counter(), set()
    for index, path in enumerate(paths, 1):
        try:
            raw = path.read_bytes()
            document = json.loads(raw)
            counts["parsed"] += 1
            if document.get("synth_version") != "1.5.5":
                raise ValueError("version")
            graph = encode(document)
            document, _ = prepare_native_corpus(document)
            validation = schema().validate(document)
            if not validation.valid:
                raise ValueError("native contract")
            document["settings"].update(FULL_PHASE_CONTROL)
            stripped = strip(document)
            identity = canonical_sha256(stripped["settings"])
            if (identity, tuple(graph.items())) in seen:
                raise ValueError("duplicate")
            seen.add((identity, tuple(graph.items())))
            author = re.sub(r"\W+", "", document.get("author", "").casefold())
            family = author or re.sub(r"\d+|[_\W]+", "", path.stem.casefold())
            candidates.append({"id": sha256(raw).hexdigest()[:20], "family": family or identity,
                               "identity": identity, "graph": graph, "path": str(path.relative_to(corpus))})
            counts["eligible_active" if graph else "eligible_empty"] += 1
        except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError) as error:
            counts[str(error) if type(error) is ValueError and len(str(error)) < 50 else "malformed"] += 1
        if index % 100 == 0:
            progress.update(index)
    return candidates, dict(counts)


def read_preset(corpus, row):
    raw = (corpus / row["path"]).read_bytes()
    if sha256(raw).hexdigest()[:20] != row["id"]:
        raise ValueError("Corpus preset changed since admission")
    document, _ = prepare_native_corpus(json.loads(raw))
    document["settings"].update(FULL_PHASE_CONTROL)
    return document


def midi(identity, view):
    rng = Random(f"{SEED}:{identity}:{view}")
    center = rng.randint(46, 76)
    performance = Performance(bpm=rng.randint(88, 140))
    style = view % 5
    if style == 0:
        notes = [(0, 0, rng.randrange(1440, 2050))]
    elif style == 1:
        notes = [(0, n * 360, rng.randint(210, 310)) for n in range(5)]
    elif style == 2:
        pattern = rng.choice(((0, 3, 7, 10), (0, 4, 7, 12), (0, 5, 9, 12)))
        notes = [(offset, n * 350, 420) for n, offset in enumerate(pattern)]
    elif style == 3:
        notes = [(offset, n * 295, 205) for n, offset in enumerate((0, 7, 12, 5, 9, 0))]
    else:
        notes = [(0, 0, 880), (rng.choice((3, 4, 7)), 40, 820),
                 (2, 970, 760), (9, 1010, 720)]
    for offset, start, length in notes:
        performance.add_note(pitch=center + offset, velocity=rng.randint(65, 105), start_tick=start,
                             duration_ticks=length)
    performance.end_tick = rng.randint(2220, 2420)
    return performance


def request(document, performance):
    return RenderRequest(preset_json=canonical_json(document), performance=performance,
                         renderer_id=FULL_CORPUS_RENDERER_ID, tail_seconds=2.)


def variants(graph, rng, view):
    """Keep native ground truth in some views and permute depths or source assignments in others."""
    if not graph or view % 4 == 0:
        return dict(graph)
    origins = sorted({source(edge) for edge in graph})
    swap = dict(zip(origins, reversed(origins), strict=True))
    def replace(edge):
        origin = swap[source(edge)] if view % 4 == 2 else source(edge)
        return origin * len(DEST) + edge % len(DEST) if edge < DIRECT else DIRECT + origin * DIRECT + replace(parent(edge))
    depths = list(graph.values())
    if view % 4 == 1:
        rng.shuffle(depths)
    return {replace(edge): value if view % 4 != 3 else value * rng.uniform(.40, .92)
            for edge, value in zip(graph, depths, strict=True)}


def context(document):
    """Fixed conditioning for each physically available LFO, independent of route use."""
    settings = document["settings"]
    rows = []
    for slot, shape in enumerate(settings["lfos"][:SOURCES], 1):
        points = np.reshape(shape["points"], (-1, 2))
        curve = np.interp(np.linspace(0, 1, 16), points[:, 0], points[:, 1]) if len(points) else np.zeros(16)
        knobs = [settings.get(f"lfo_{slot}_{name}", 0.) for name in
                 ("frequency", "phase", "sync", "sync_type", "tempo", "smooth_mode",
                  "smooth_time", "fade_time", "delay_time", "stereo")]
        rows.append(np.concatenate((curve, np.tanh(np.array(knobs) / 4))))
    return np.asarray(rows, dtype=np.float32)
