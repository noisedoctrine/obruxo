"""Qualify native holdouts first, and cache accepted training views per preset."""
from collections import Counter
from functools import lru_cache
from random import Random

import numpy as np
from scipy.io import wavfile

from frozen_retrieval.encoders import load_adapter, load_checkpoint_lock, resolve_checkpoint
from obruxo_data.hashing import canonical_sha256
from obruxo_training.audit import write_json
from issue174_heads import read_tokens, reduce_grid
from issue193_corpus_data import RATE, midi, strip
from issue193_corpus_prepare import distance, load_features, mel, save_features, stereo_features
from issue193_wide_data import CAP, MEL_FLOOR, SEED, canonical, descriptor, edge_to, insert, load_document, position


@lru_cache(maxsize=6)
def preset(corpus, path, digest):
    return load_document(corpus, {"path": path, "digest": digest})


def document(corpus, row):
    return preset(corpus, row["path"], row["digest"])


def graph_of(row):
    return tuple(tuple(edge) for edge in row["graph"])


def erase(graph, row):
    """Delete a leaf so that the remaining graph retains every dependency."""
    if any(position(edge[1]) == row for edge in graph):
        return graph
    kept = [i for i in range(len(graph)) if i != row]
    slots = {old: new for new, old in enumerate(kept)}
    return canonical(tuple((graph[i][0], edge_to(graph[i][1], slots), *graph[i][2:]) for i in kept))


def leaves(graph):
    parents = {position(edge[1]) for edge in graph}
    return [i for i in range(len(graph)) if i not in parents]


def augment(graph, view, rng):
    if view < 2 or not graph:
        return graph
    if view % 2 == 1 and len(graph) > 1:
        # Removing a real leaf makes a valid new graph while preserving its audible parent.
        return erase(graph, rng.choice(leaves(graph)))
    depths = [edge[2] for edge in graph]
    if len(depths) > 1:
        rng.shuffle(depths)
    return canonical(tuple((edge[0], edge[1], float(np.clip(amount * rng.uniform(.65, 1.2), -1, 1)), *edge[3:])
                           for edge, amount in zip(graph, depths, strict=True)))


def corrupt(graph, rng, alternative):
    kind = rng.choice(("keep", "remove", "refit", "add")) if graph else rng.choice(("keep", "add"))
    if kind == "keep":
        return graph, (0, 0, None)
    if kind == "remove":
        index = rng.choice(leaves(graph))
        # Insertion supervision must use the parent index as seen by the current graph.
        current = erase(graph, index)
        missing = graph[index]
        dep = position(missing[1])
        if dep is not None:
            # Dropout focuses on direct/leaf edges with a unique identifiable parent.
            parent = graph[dep]
            if current.count(parent) != 1:
                return graph, (0, 0, None)
            missing = (missing[0], edge_to(missing[1], {dep: current.index(parent)}), *missing[2:])
        return current, (1, 0, missing)
    if kind == "refit":
        index = rng.randrange(len(graph))
        old = graph[index]
        new = (*old[:2], float(np.clip(old[2] * rng.choice((-.7, .4, 1.45)), -1, 1)), *old[3:])
        current = list(graph)
        current[index] = new
        return tuple(current), (3, index, old)
    if len(graph) == CAP or alternative is None:
        return graph, (0, 0, None)
    return (*graph, alternative), (2, len(graph), None)


class Features:
    def __init__(self, args):
        lock = load_checkpoint_lock(args.checkpoint_root / "checkpoint-lock.json")
        self.checkpoint, self.entry, self.digest = resolve_checkpoint("clap_music", args.checkpoint_root, lock)
        self.args = args
        self.adapter = None
        self.path = args.output / "feature-input.wav"

    def get(self, wave):
        if self.adapter is None:
            self.adapter = load_adapter("clap_music", self.checkpoint, self.entry, self.digest,
                                        checkpoint_root=self.args.checkpoint_root, device=self.args.device)
        wavfile.write(self.path, RATE, wave)
        grid, tokens = read_tokens(self.adapter, self.path)
        return {"feature": reduce_grid(grid, tokens)["temporal"].half().numpy(), "stereo": stereo_features(wave)}


def observe(qualified, original, base, identity, perf, view, graph, render):
    """Measure codec fidelity and route audibility on the same performance."""
    prefix = f"{identity}/view{view}"
    if graph:
        jobs = [(f"{prefix}/source", original, perf), (f"{prefix}/codec", insert(base, graph), perf),
                (f"{prefix}/stripped", base, perf)]
        if view == 0:
            jobs.append((f"{prefix}/repeat", original, perf))
        rendered = render(jobs)
        if any(wave is None for wave in rendered):
            return None, "failed render"
        reference, restored, stripped = rendered[:3]
    else:
        # Empty and unconnected/zero-depth graphs also undergo codec fidelity verification.
        rendered = render([(f"{prefix}/source", original, perf), (f"{prefix}/stripped", base, perf)])
        if any(wave is None for wave in rendered):
            return None, "failed render"
        reference, restored = rendered
        stripped = restored
    target = mel(reference)
    noise = distance(target, mel(rendered[3])) if len(rendered) == 4 else qualified
    oracle = distance(target, mel(restored))
    if oracle > max(5e-7, noise * 2) or noise > 5e-5:
        return None, "round-trip drift"
    effect = distance(target, mel(stripped))
    energy = float(np.mean([value.mean() for value in target]))
    audible = bool(graph) and effect > max(MEL_FLOOR, 4 * noise, .01 * energy)
    return (reference, {"view": view, "mel": target, "repeat": noise, "oracle": oracle,
                        "no_route": effect, "audible": audible}), None


def holdout(args, row, render, features):
    original = document(args.corpus, row)
    base = strip(original)
    graph = graph_of(row)
    roles = (0, 1, 4) if row["fold"] == "dev" else (0, 2, 3)
    panels, observation, noise = [], None, 0.
    for view in roles:
        result, rejected = observe(noise, original, base, row["id"], midi(row["id"], view), view, graph, render)
        if result is None:
            return [], rejected
        wave, panel = result
        if view == 0:
            observation = features.get(wave)
            noise = panel["repeat"]
        else:
            panels.append(panel)
    return [{**row, **observation, **descriptor(base), "panels": panels}], None


def training(args, row, render, features, alternatives):
    original = document(args.corpus, row)
    base = strip(original)
    graph = graph_of(row)
    info = descriptor(base)
    jobs, labels = [], []
    for view in range(args.views):
        rng = Random(f"{SEED}:{row['id']}:{view}:augment")
        target = augment(graph, view, rng)
        possible = [edge for edge in alternatives if all(edge[:2] != existing[:2] for existing in target)]
        current, action = corrupt(target, rng, rng.choice(possible) if possible else None)
        perf = midi(row["id"], view)
        doc = original if target == graph else insert(base, target)
        jobs.extend([(f"{row['id']}/train{view}", doc, perf),
                     (f"{row['id']}/corrupt{view}", insert(base, current), perf)])
        labels.append((view, target, current, action))
    results = render(jobs)
    accepted = []
    for offset, (view, target, current, action) in enumerate(labels):
        audio, state_audio = results[2 * offset:2 * offset + 2]
        if audio is None or state_audio is None:
            continue
        accepted.append({"id": row["id"], "group": row["group"], "view": view, "graph": [list(x) for x in target],
                         "current": [list(x) for x in current], "action": list(action[:2]) + [list(action[2])
                         if action[2] is not None else None], "feedback": stereo_features(state_audio),
                         **info, **features.get(audio)})
    return accepted, None if accepted else "no accepted render pairs"


def collect(args, plan, render, progress, *, holdouts):
    cache = args.output / ("holdout-cache" if holdouts else "train-cache")
    cache.mkdir(exist_ok=True)
    rows = [row for row in plan["candidates"] if (row["fold"] != "train") == holdouts]
    features = Features(args)
    base_rows = [row for row in plan["candidates"] if row["fold"] == "train"]
    alternatives = sorted({edge for row in base_rows for edge in graph_of(row) if position(edge[1]) is None})
    signature = canonical_sha256({"plan": plan, "views": args.views, "checkpoint": features.digest,
                                  "scope": "broad-v1", "tail": 4.})
    progress.set("Qualify real development and locked test panels" if holdouts else "Cache augmented training examples",
                 len(rows), 2 if holdouts else 3)
    output = {"train": [], "dev": [], "test": []}
    qa = Counter()
    for index, row in enumerate(rows, 1):
        if (args.output / "stop.request").exists():
            raise InterruptedError("Worker stop requested")
        saved = cache / f"{row['id']}.pt"
        if saved.exists():
            record = load_features(saved)
            if record["signature"] != signature:
                raise ValueError("Cached examples were prepared under a different plan")
        else:
            records, error = (holdout(args, row, render, features) if holdouts else
                              training(args, row, render, features, alternatives))
            record = {"signature": signature, "records": records, "error": error}
            save_features(saved, record)
        output[row["fold"]].extend(record["records"])
        if record["error"]:
            qa[f"{row['fold']}:{'routed' if row['graph'] else 'empty'}:{record['error']}"] += 1
        progress.update(index)
    features.path.unlink(missing_ok=True)
    counts = {"qa": dict(qa), "checkpoint": features.digest}
    for fold, eligible in output.items():
        if not eligible:
            continue
        roots = {row["id"] for row in eligible}
        audible = [row for row in eligible if any(panel["audible"] for panel in row.get("panels", []))]
        counts[fold] = {"examples": len(eligible), "roots": len(roots),
                        "groups": len({row["group"] for row in eligible}),
                        "routed": sum(bool(row["graph"]) for row in eligible),
                        "empty": sum(not row["graph"] for row in eligible),
                        "audible_roots": len(audible), "audible_groups": len({row["group"] for row in audible}),
                        "nested_roots": len({row["id"] for row in eligible
                                             if any(position(edge[1]) is not None for edge in row["graph"])}),
                        "typed_topologies": len({tuple(tuple(edge[:2]) for edge in row["graph"]) for row in eligible})}
    write_json(args.output / ("qualification.json" if holdouts else "training-inputs.json"), counts)
    return output, counts
