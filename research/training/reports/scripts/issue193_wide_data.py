"""Study a broad sparse subset of the native Vital 1.5.5 modulation graph."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from obruxo_data.hashing import canonical_json, canonical_sha256
from obruxo_data.render.base import FULL_CORPUS_RENDERER_ID, RenderRequest
from obruxo_data.render.corpus_inputs import prepare_native_corpus
from obruxo_training.reproducibility import FULL_PHASE_CONTROL

from issue193_corpus_data import context, schema, strip


CAP = 16
SEED = 193
MEL_FLOOR = 1e-5
DEP = re.compile(r"modulation_(\d+)_(amount|power)\Z")


@lru_cache(maxsize=1)
def vocabulary():
    contract = schema()
    sources = tuple(sorted(set(contract.sources) - {""}))
    dests = tuple(sorted(key for key in set(contract.destinations) - {""}
                         if not key.startswith("modulation_")))
    controls = tuple(sorted(key for key in contract.scalar_names if not key.startswith("modulation_")))
    ranges = tuple(max(abs(contract.parameters[f"modulation_1_{key}"]["min"]),
                       abs(contract.parameters[f"modulation_1_{key}"]["max"]))
                   for key in ("amount", "power"))
    return sources, dests, controls, ranges


def position(edge):
    n = len(vocabulary()[1])
    return None if edge < n else (edge - n) // 2


def edge_to(dest, mapping):
    idx = position(dest)
    return dest if idx is None else len(vocabulary()[1]) + 2 * mapping[idx] + (dest - len(vocabulary()[1])) % 2


def canonical(graph):
    """Preserve distinct duplicate edges and rewrite both native dependency types."""
    @lru_cache(maxsize=None)
    def key(index):
        source, dest, amount, power, bipolar, stereo = graph[index]
        dep = position(dest)
        endpoint = (0, dest) if dep is None else (1, key(dep), (dest - len(vocabulary()[1])) % 2)
        return endpoint, source, bipolar, stereo, amount, power
    order = sorted(range(len(graph)), key=key)
    slots = {old: new for new, old in enumerate(order)}
    return tuple((graph[i][0], edge_to(graph[i][1], slots), *graph[i][2:]) for i in order)


def encode(document):
    sources, dests, _, bounds = vocabulary()
    settings = document["settings"]
    native = settings["modulations"]
    live = {i for i, route in enumerate(native, 1) if route["source"] and route["destination"]
            and settings[f"modulation_{i}_amount"] and not settings[f"modulation_{i}_bypass"]}
    # A zero-depth edge can become audible when another edge modulates its depth.
    visited, active = set(), set()
    def admit(i):
        if i in active:
            raise ValueError("feedback cycle")
        if i in visited:
            return
        if not 1 <= i <= len(native):
            raise ValueError("orphan dependency")
        route = native[i - 1]
        if not route["source"] or not route["destination"] or settings[f"modulation_{i}_bypass"]:
            raise ValueError("dependency on inactive route")
        active.add(i)
        dependency = DEP.fullmatch(route["destination"])
        if dependency:
            admit(int(dependency[1]))
        active.remove(i)
        visited.add(i)
    for index in live:
        admit(index)
    if len(visited) > CAP:
        raise ValueError("route cap")
    slots = {old: new for new, old in enumerate(sorted(visited))}
    graph = []
    for native_slot in sorted(visited):
        route = native[native_slot - 1]
        if (mapping := route.get("line_mapping")) and (mapping["points"] != [0, 0, 1, 1]
                or any(mapping["powers"]) or mapping["smooth"]):
            raise ValueError("custom remap")
        src = route["source"]
        dep = DEP.fullmatch(route["destination"])
        if src not in sources:
            raise ValueError("unknown source")
        if dep:
            dest = len(dests) + slots[int(dep[1])] * 2 + (dep[2] == "power")
        elif route["destination"] in dests:
            dest = dests.index(route["destination"])
        else:
            raise ValueError("unknown destination")
        values = tuple(float(settings[f"modulation_{native_slot}_{key}"])
                       for key in ("amount", "power", "bipolar", "stereo"))
        if any(abs(value) > bound + 1e-7 for value, bound in zip(values[:2], bounds, strict=True)):
            raise ValueError("depth or power range")
        graph.append((sources.index(src), dest, values[0] / bounds[0], values[1] / bounds[1],
                      int(values[2]), int(values[3])))
    return canonical(graph)


def insert(stripped, graph):
    sources, dests, _, bounds = vocabulary()
    doc = deepcopy(stripped)
    settings = doc["settings"]
    for index, (origin, dest, amount, power, bipolar, stereo) in enumerate(graph, 1):
        target = dests[dest] if dest < len(dests) else (
            f"modulation_{position(dest) + 1}_{'power' if (dest - len(dests)) % 2 else 'amount'}")
        name = f"modulation_{index}"
        settings["modulations"][index - 1] = {"source": sources[origin], "destination": target}
        settings.update({f"{name}_amount": float(np.float32(np.clip(amount, -1, 1) * bounds[0])),
                         f"{name}_power": float(np.float32(np.clip(power, -1, 1) * bounds[1])),
                         f"{name}_bipolar": float(bipolar), f"{name}_stereo": float(stereo)})
    return doc


def load_document(corpus, entry):
    raw = (corpus / entry["path"]).read_bytes()
    if sha256(raw).hexdigest() != entry["digest"]:
        raise ValueError("Corpus preset changed since membership freeze")
    document, _ = prepare_native_corpus(json.loads(raw))
    document["settings"].update(FULL_PHASE_CONTROL)
    return document


def request(document, performance):
    return RenderRequest(preset_json=canonical_json(document), performance=performance,
                         renderer_id=FULL_CORPUS_RENDERER_ID, tail_seconds=4.)


def descriptor(document):
    settings = document["settings"]
    base = np.array([settings[key] for key in vocabulary()[2]], dtype=np.float32)
    return {"lfos": context(document), "base": np.arcsinh(base) / 4.}


def family(document, relative):
    author = re.sub(r"[^a-z0-9]", "", document.get("author", "").casefold())
    title = document.get("preset_name") or Path(relative).stem
    name = re.sub(r"\b(?:v|ver|version|rev)?\s*\d+\b|[^a-z]", "", title.casefold())
    return f"{author}:{name or Path(relative).stem.casefold()}", author


def membership(corpus, snapshot, progress):
    records = json.loads((snapshot / "members.json").read_text(encoding="utf-8"))["records"]
    seen, candidates, counts = set(), [], Counter()
    eligible = [row for row in records if row["static_eligible"]]
    progress.set("Screen frozen corpus membership against broad graph codec", len(eligible), 1)
    for index, row in enumerate(eligible, 1):
        identity = row["identity"]
        key = identity["state"]
        if key in seen:
            continue
        seen.add(key)
        fold = {"train": "train", "validation": "dev", "test": "test"}[row["split"]]
        entry = {"id": key, "path": row["relative_path"], "digest": identity["raw"], "fold": fold}
        try:
            document = load_document(corpus, entry)
            graph = encode(document)
            stripped = strip(document)
        except (OSError, ValueError, KeyError, TypeError) as error:
            counts[f"{fold}:excluded:{str(error)[:100]}"] += 1
            continue
        group, author = family(document, entry["path"])
        counts[f"{fold}:static:{'routed' if graph else 'empty'}"] += 1
        candidates.append({**entry, "family": group, "author": author, "graph": [list(x) for x in graph],
                           "background": canonical_sha256(stripped["settings"])})
        if index % 25 == 0:
            progress.update(index)
    # Never move a reserved source into training. Link the exact backgrounds and name families.
    parents = {}
    def root(key):
        while key in parents:
            key = parents[key]
        return key
    for row in candidates:
        a, b = root(("family", row["family"])), root(("state", row["background"]))
        if a != b:
            parents[b] = a
    priority = {"train": 0, "dev": 1, "test": 2}
    strongest = {}
    for row in candidates:
        group = root(("family", row["family"]))
        row["group"] = canonical_sha256(list(group))[:20]
        strongest[group] = max(strongest.get(group, "train"), row["fold"], key=priority.get)
    selected = []
    for row in candidates:
        if strongest[root(("family", row["family"]))] == row["fold"]:
            selected.append(row)
        else:
            counts[f"{row['fold']}:family_overlap"] += 1
    progress.update(len(eligible))
    return {"candidates": selected, "counts": dict(counts)}
