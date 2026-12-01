"""Native paired evaluation and topology-aware route scoring."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from time import monotonic

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from issue193_corpus_data import midi, strip
from issue193_corpus_prepare import distance, mel, stereo_features
from issue193_wide_data import insert, position, vocabulary
from issue193_wide_models import editor_step, one_pass
from issue193_wide_prepare import document, graph_of

STEPS = (0, 1, 2, 3)


def source_keys(base):
    settings = base["settings"]
    keys = {}
    for slot in range(1, 9):
        prefix = f"lfo_{slot}_"
        shape = {key: value for key, value in settings["lfos"][slot - 1].items() if key != "name"}
        knobs = {key.removeprefix(prefix): value for key, value in settings.items() if key.startswith(prefix)}
        keys[f"lfo_{slot}"] = sha256(json.dumps([shape, knobs], sort_keys=True).encode()).hexdigest()
    return tuple(keys.get(source, source) for source in vocabulary()[0])


def topology_levels(graph):
    depth = []
    for route in graph:
        parent = position(route[1])
        depth.append(0 if parent is None else 1 + depth[parent])
    return depth


def compare_routes(keys, target, observed):
    levels_ref, levels_obs = topology_levels(target), topology_levels(observed)
    roots = {}
    amount_error = power_error = 0.
    matches = complete = nested = 0
    n = len(vocabulary()[1])

    def groups(graph, levels, depth, aligned):
        found = defaultdict(list)
        for i, route in enumerate(graph):
            if levels[i] != depth:
                continue
            source, target = route[:2]
            parent = position(target)
            ref = (0, target) if parent is None else (1, aligned.get(parent, -1), (target - n) % 2)
            found[keys[source], ref].append(i)
        return found

    for depth in range(1 + max((*levels_ref, *levels_obs), default=0)):
        reference = groups(target, levels_ref, depth, {i: i for i in range(len(target))})
        predicted = groups(observed, levels_obs, depth, roots)
        for key in reference.keys() & predicted.keys():
            wanted, got = reference[key], predicted[key]
            a, b = np.asarray([target[i][2:] for i in wanted]), np.asarray([observed[i][2:] for i in got])
            errors = np.abs(a[:, None] - b[None, :])
            ixs, jxs = linear_sum_assignment(errors.sum(axis=2))
            for i, j in zip(ixs, jxs, strict=True):
                roots[got[j]] = wanted[i]
                matches += 1
                nested += depth > 0
                e = errors[i, j]
                amount_error += e[0]
                power_error += e[1]
                complete += bool(e[0] <= .15 and e[1] <= .15 and e[2] == 0 and e[3] == 0)
    return {"matches": matches, "complete": complete, "nested_matches": nested,
            "target": len(target), "predicted": len(observed),
            "nested_target": sum(level != 0 for level in levels_ref),
            "depth_error": float(amount_error), "power_error": float(power_error)}


class NativePanel:
    def __init__(self, args, rows, batch, render, *, locked, deadline=math.inf):
        self.rows, self.batch, self.render = rows, batch, render
        # Keep only the serializable prepared routing labels in results.
        self.bases = [strip(document(args.corpus, row)) for row in rows]
        self.source_keys = [source_keys(base) for base in self.bases]
        self.feedback, self.scores = {}, {}
        self.deadline, self.locked = deadline, locked

    def run(self, pairs, label, *, for_feedback=False):
        cache = self.feedback if for_feedback else self.scores
        new = list(dict.fromkeys(key for key in pairs if key not in cache))
        for offset in range(0, len(new), 12):
            remaining = self.deadline - monotonic()
            if remaining < 15:
                raise TimeoutError("Training deadline reached before next native scoring batch")
            chunk = new[offset:offset + 12]
            jobs = [(f"{label}/{self.rows[i]['id']}/{view}", insert(self.bases[i], graph),
                     midi(self.rows[i]["id"], view)) for i, graph, view in chunk]
            waveforms = self.render(jobs, timeout=min(45., remaining / 3))
            for key, wave in zip(chunk, waveforms, strict=True):
                i, _, view = key
                if for_feedback:
                    cache[key] = stereo_features(wave)
                elif wave is None:
                    cache[key] = None
                else:
                    reference = next(panel["mel"] for panel in self.rows[i]["panels"] if panel["view"] == view)
                    cache[key] = distance(reference, mel(wave))
        return [cache[key] for key in pairs]

    def evaluate(self, model, label, *, threshold=.5, anchor=None):
        model.eval()
        if model.arm == "one_pass":
            graphs, _ = one_pass(model, self.batch, threshold)
            return {0: self.score(graphs, label)}
        graphs = list(anchor)
        ended = [False] * len(graphs)
        progression = {0: graphs}
        for step in STEPS[1:]:
            live = [i for i in range(len(graphs)) if not ended[i]]
            next_graphs = list(graphs)
            if live:
                feedback = (self.run([(i, graphs[i], 0) for i in live], f"{label}/feedback{step}", for_feedback=True)
                            if model.arm == "listening" else np.zeros((len(live), 16, 12), dtype=np.float32))
                tensor = torch.as_tensor(np.asarray(feedback), device=self.batch.audio.device)
                states = editor_step(model, self.batch.take(live), [graphs[i] for i in live], tensor)
                for i, (graph, stopped) in zip(live, states, strict=True):
                    next_graphs[i], ended[i] = graph, stopped
            graphs = next_graphs
            progression[step] = graphs
        checkpoints = STEPS if self.locked else (STEPS[-1],)
        return {step: self.score(progression[step], f"{label}/step{step}") for step in checkpoints}

    def score(self, graphs, label):
        pairs = []
        route_data = []
        for i, (row, graph) in enumerate(zip(self.rows, graphs, strict=True)):
            route_data.append(compare_routes(self.source_keys[i], graph_of(row), graph))
            panels = row["panels"] if self.locked else row["panels"][:1]
            pairs.extend((i, graph, panel["view"]) for panel in panels)
        scores = self.run(pairs, label)
        results = []
        for (i, graph, view), score in zip(pairs, scores, strict=True):
            row = self.rows[i]
            panel = next(value for value in row["panels"] if view == value["view"])
            results.append({"id": row["id"], "family": row["group"], "view": view, "graph": [list(e) for e in graph],
                            "transfer": score, "no_route": panel["no_route"], "oracle": panel["oracle"],
                            "repeat": panel["repeat"], "audible": panel["audible"], **route_data[i]})
        return results


def penalty(row):
    return row["transfer"] if row["transfer"] is not None else max(.003, 2 * row["no_route"])


def selection(rows):
    routed = [penalty(row) for row in rows if row["audible"]]
    clean = [penalty(row) for row in rows if row["target"] == 0]
    # Keep calibration on audible movement and native route-free behavior on one scale.
    return float(np.mean([np.mean(values) for values in (routed, clean) if values]))


@torch.no_grad()
def calibrate(model, batch, rows):
    model.eval()
    _, presence = one_pass(model, batch, .5)
    truth = np.asarray([bool(row["graph"]) for row in rows])
    total_positive, total_negative = max(1, int(truth.sum())), max(1, int((~truth).sum()))
    def key(threshold):
        predicted = presence >= threshold
        balanced = ((truth & predicted).sum() / total_positive + (~truth & ~predicted).sum() / total_negative) / 2
        return float(balanced), -abs(threshold - .5)
    return max((.25, .35, .5, .65, .8), key=key)
