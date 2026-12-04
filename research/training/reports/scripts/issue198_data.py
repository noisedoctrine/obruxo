"""Native preset admission and controlled routing edits for Issue 198."""
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from random import Random
import re

from obruxo_data.hashing import canonical_sha256
from obruxo_data.render.corpus_inputs import prepare_native_corpus

from issue193_corpus_data import schema

COMPONENTS = ("osc_1", "osc_2", "osc_3", "filter_1", "filter_2")
CONTROLS = ("level", "pan", "tune", "cutoff", "resonance")
PAIRS = tuple((i, j) for i in range(5) for j in (range(3) if i < 3 else range(3, 5)))
DEST = tuple(f"{COMPONENTS[i]}_{CONTROLS[j]}" for i, j in PAIRS)
LIMIT = (.39, .31, .11, .34, .26)
SOURCES, CAP, SEED = 8, 8, 198
ORIGIN = re.compile(r"lfo_([1-8])$")
SLOT = re.compile(r"modulation_(\d+)_[a-z_]+$")
FIELDS = ("amount", "bypass", "stereo", "bipolar", "power")


def inventory(settings):
    return [bool(settings.get(f"{prefix}_on", 0)) for prefix in COMPONENTS]


def partition(settings):
    """Identify simple direct routes and reusable physical slots."""
    routes = settings["modulations"]
    referenced = {int(match[1]) for route in routes if (match := SLOT.fullmatch(route["destination"]))}
    candidates, free = defaultdict(list), []
    for slot, route in enumerate(routes, 1):
        if slot in referenced:
            continue
        if not route["source"] and not route["destination"]:
            free.append(slot)
            continue
        match = ORIGIN.fullmatch(route["source"])
        dest = route["destination"]
        amount = settings[f"modulation_{slot}_amount"]
        mapping = route.get("line_mapping")
        if (not match or dest not in DEST or not amount or
                not settings[f"{COMPONENTS[PAIRS[DEST.index(dest)][0]]}_on"] or
                any(settings.get(f"modulation_{slot}_{key}", 0) for key in FIELDS[1:]) or
                (mapping and (mapping["points"] != [0, 0, 1, 1] or any(mapping["powers"]) or mapping["smooth"]))):
            continue
        d = DEST.index(dest)
        if abs(amount) <= LIMIT[PAIRS[d][1]] + 1e-7:
            candidates[(int(match[1]) - 1, d)].append((slot, amount))
    editable = sorted((s, d, slot, depth) for (s, d), group in candidates.items() if len(group) == 1
                      for slot, depth in group)[:CAP]
    return [(s, d, depth) for s, d, _, depth in editable], [slot for _, _, slot, _ in editable], free


@lru_cache(maxsize=1)
def template_settings():
    return schema().template()["settings"]


def apply(document, graph):
    """Replace the editable subgraph and preserve all other occupied slots."""
    result = deepcopy(document)
    settings = result["settings"]
    original, owned, free = partition(settings)
    previous = {(s, d): slot for (s, d, _), slot in zip(original, owned, strict=True)}
    incoming = {(s, d): depth for s, d, depth in graph}
    if len(incoming) != len(graph) or len(graph) > min(CAP, len(owned) + len(free)):
        raise ValueError("Graph exceeds editable route capacity")
    template = template_settings()
    slots = settings["modulations"]
    for key, slot in previous.items():
        if key in incoming:
            settings[f"modulation_{slot}_amount"] = float(incoming[key])
        else:
            slots[slot - 1] = deepcopy(template["modulations"][slot - 1])
            for field in FIELDS:
                name = f"modulation_{slot}_{field}"
                settings[name] = template[name]
            free.append(slot)
    for (source, dest), slot in zip(sorted(incoming.keys() - previous.keys()), sorted(free)):
        slots[slot - 1] = {"source": f"lfo_{source + 1}", "destination": DEST[dest]}
        for name, value in zip(FIELDS, (float(incoming[source, dest]), 0., 0., 0., 0.), strict=True):
            settings[f"modulation_{slot}_{name}"] = value
    return result


def read_preset(corpus, row):
    raw = (corpus / row["path"]).read_bytes()
    if sha256(raw).hexdigest()[:20] != row["id"]:
        raise ValueError("Preset changed since admission")
    return prepare_native_corpus(json.loads(raw))[0]


def scan(corpus, progress):
    paths = sorted(corpus.rglob("*.vital"))
    progress.set("Screen Vital preset corpus", len(paths), 1)
    counts, rows, seen = Counter(), [], set()
    for index, path in enumerate(paths, 1):
        if index % 50 == 0:
            if (progress.output / "stop.request").exists():
                raise InterruptedError("Stop requested")
            progress.update(index)
        try:
            raw = path.read_bytes()
            doc = json.loads(raw)
            if doc.get("synth_version") != "1.5.5":
                counts["version"] += 1
                continue
            doc, _ = prepare_native_corpus(doc)
            settings = doc["settings"]
            mask = inventory(settings)
            if not any(mask[:3]):
                counts["no_active_oscillator"] += 1
                continue
            graph, owned, free = partition(settings)
            if not free:
                counts["no_safe_slots"] += 1
                continue
            if not schema().validate(doc).valid:
                counts["contract"] += 1
                continue
            background = canonical_sha256(apply(doc, [])["settings"] if graph else settings)
            key = (background, tuple(graph))
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            author = re.sub(r"\W+", "", (doc.get("author") or "").casefold())
            name = re.sub(r"\d+|[_\W]+", "", path.stem.casefold())
            rows.append({"id": sha256(raw).hexdigest()[:20], "path": str(path.relative_to(corpus)),
                         "identity": background, "author": author, "name": name,
                         "inventory": mask, "graph": graph, "capacity": min(CAP, len(owned) + len(free))})
            counts["eligible"] += 1
            counts["eligible_with_editable_routes"] += bool(graph)
            counts["eligible_dual_oscillator"] += sum(mask[:3]) >= 2
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
            counts["malformed"] += 1
    progress.update(len(paths), log=True, message=f"{len(rows)} eligible distinct presets")
    return {"counts": dict(counts), "rows": rows}


def split(rows, limits):
    parents = {}

    def find(key):
        while parents.setdefault(key, key) != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for row in rows:
        anchor = find("background:" + row["identity"])
        kind, value = ("author", row["author"]) if row["author"] else ("name", row["name"])
        if value:
            parents[find(f"{kind}:{value}")] = anchor
    groups = defaultdict(list)
    for row in rows:
        groups[find("background:" + row["identity"])].append(row)
    rng = Random(SEED)
    groups = list(groups.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    folds = {f: [] for f in ("train", "validation", "test")}
    shares = dict(zip(folds, (.68, .14, .18), strict=True))
    for group in groups:
        fold = min(folds, key=lambda f: len(folds[f]) / shares[f])
        family = min(r["id"] for r in group)
        folds[fold].extend({**row, "family": family} for row in group)
    for (fold, items), limit in zip(folds.items(), limits, strict=True):
        rng.shuffle(items)
        if fold != "train":
            buckets = defaultdict(list)
            for row in items:
                buckets[(bool(row["graph"]), sum(row["inventory"][:3]) > 1)].append(row)
            order = sorted(buckets, reverse=True)
            items = [buckets[key][i] for i in range(max(map(len, buckets.values()), default=0))
                     for key in order if i < len(buckets[key])]
        folds[fold] = items[:limit]
    return folds


def variants(row, document):
    """Produce isolated add, remove, and move contrasts from a shared anchor."""
    graph = [tuple(edge) for edge in row["graph"]]
    result = {"native": graph}
    rng = Random(f"{SEED}/{row['id']}")
    oscillators = [i for i, enabled in enumerate(row["inventory"][:3]) if enabled]
    rng.shuffle(oscillators)
    a = oscillators[0]
    used = {(r["source"], r["destination"]) for r in document["settings"]["modulations"] if r["source"]}

    def allowed(s, d, edges):
        return (f"lfo_{s + 1}", DEST[d]) not in used and all((s, d) != edge[:2] for edge in edges)

    usable = [edge for edge in graph if PAIRS[edge[1]][0] in oscillators[:2]]
    if usable:
        pivot, anchor, base = rng.choice(usable), graph, "native"
    else:
        choices = [(s, d) for s in range(SOURCES) for d, (i, _) in enumerate(PAIRS)
                   if i == a and allowed(s, d, graph)]
        if len(graph) >= row["capacity"] or not choices:
            return result, []
        s, d = rng.choice(choices)
        depth = rng.choice((-1, 1)) * rng.uniform(.35, .90) * LIMIT[PAIRS[d][1]]
        pivot = (s, d, depth)
        anchor, base = sorted([*graph, pivot]), "add"
        result[base] = anchor
    contrasts = []
    removed = [edge for edge in anchor if edge != pivot]
    if base == "native":
        result["remove"] = removed
        contrasts.append(("native", "remove", "remove"))
    else:
        contrasts.append(("native", "add", "add"))
    current, control = PAIRS[pivot[1]]
    if len(oscillators) > 1:
        other = next(i for i in oscillators if current != i)
        dest = PAIRS.index((other, control))
        if allowed(pivot[0], dest, anchor):
            new_edge = (pivot[0], dest, pivot[2])
            result["move"] = sorted([*removed, new_edge])
            contrasts.append((base, "move", "move"))
            if len(anchor) < row["capacity"]:
                result["both"] = sorted([*anchor, new_edge])
                contrasts.append((base, "both", "add"))
    else:
        choices = [d for d, (i, _) in enumerate(PAIRS) if i == a and allowed(pivot[0], d, anchor)]
        if choices:
            dest = rng.choice(choices)
            depth = pivot[2] * LIMIT[PAIRS[dest][1]] / LIMIT[control]
            result["move"] = sorted([*removed, (pivot[0], dest, depth)])
            contrasts.append((base, "move", "move"))
    return result, contrasts


def equivalences(document):
    """Allow only exchanges whose settings and protected routing are invariant."""
    settings = document["settings"]
    referenced = [r["destination"] for r in settings["modulations"] if r["source"]]
    _, owned, _ = partition(settings)
    protected = [r for slot, r in enumerate(settings["modulations"], 1)
                 if slot not in owned and r["source"]]
    groups = defaultdict(list)
    for index, shape in enumerate(settings["lfos"]):
        prefix = f"lfo_{index + 1}_"
        if any(d.startswith(prefix) for d in referenced) or any(r["source"] == prefix[:-1] for r in protected):
            continue
        knobs = {k[len(prefix):]: v for k, v in settings.items() if k.startswith(prefix)}
        groups[canonical_sha256([shape, knobs])].append(index)
    source = [group for group in groups.values() if len(group) > 1]
    groups.clear()
    # Oscillator cross modulation can reference another physical oscillator implicitly.
    if not any(settings.get(f"osc_{k}_distortion_type") for k in (1, 2, 3)):
        for index, wave in enumerate(settings["wavetables"]):
            slot = index + 1
            prefix = f"osc_{slot}_"
            if (not settings[prefix + "on"] or settings[prefix + "random_phase"]
                    or any(r["destination"].startswith(prefix) for r in protected)):
                continue
            knobs = {k[len(prefix):]: v for k, v in settings.items() if k.startswith(prefix)}
            inputs = [settings.get(f"{group}_osc{slot}_input") for group in ("filter_1", "filter_2", "filter_fx")]
            groups[canonical_sha256([wave, knobs, inputs, settings["custom_warps"][index]])].append(index)
    return {"source": source, "oscillator": [group for group in groups.values() if len(group) > 1]}
