"""Native route-move and source-sharing interventions. Inputs to probes are audio only."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product
import re

import numpy as np

from issue193_corpus_data import midi
from issue193_corpus_prepare import distance, mel, load_features
from issue198_data import PAIRS, LIMIT, apply, partition, read_preset, template_settings, variants
from issue200_common import fingerprint, membership, order, oscillators, probe, save_outcomes
from obruxo_training.audit import write_json


def unused_sources(settings):
    routes = settings["modulations"]
    return [i for i in range(8) if all(r["source"] != f"lfo_{i + 1}" and
            not r["destination"].startswith(f"lfo_{i + 1}_") for r in routes)]


def whole_swap(doc, a, b):
    original = doc["settings"]
    if any(original.get(f"osc_{i}_distortion_type") for i in (1, 2, 3)) or any(
            r["destination"].endswith("distortion_type") for r in original["modulations"]):
        return None
    switched = deepcopy(doc)
    s = switched["settings"]
    def rename(name):
        def change(match):
            value = int(match[2]) - 1
            return match[1] + str(1 + {a: b, b: a}.get(value, value))
        return re.sub(r"(osc_?)([1-3])(?=_|$)", change, name)
    for key, value in original.items():
        new = rename(key)
        if new != key:
            if new not in original:
                return None
            s[new] = value
    for field in ("wavetables", "custom_warps"):
        s[field][a], s[field][b] = s[field][b], s[field][a]
    for route in s["modulations"]:
        for field in ("source", "destination"):
            route[field] = rename(route[field])
    return switched


def quartet(row, doc):
    original = [tuple(e) for e in row["graph"]]
    cases, _ = variants(row, doc)
    active = [i for i, on in enumerate(row["inventory"][:3]) if on]
    # Reuse the exact #198 contrast whenever it forms a complete quartet.
    if "move" in cases and "both" in cases:
        off, first = ("native", "add") if "add" in cases else ("remove", "native")
        delta = set(cases[first]) - set(cases[off])
        if len(delta) == 1:
            s, d, v = delta.pop()
            osc, control = PAIRS[d]
            other = next((i for i in active if i != osc), None)
            if osc in active and other is not None and control < 3:
                target = (s, PAIRS.index((other, control)), v)
                if set(cases["move"]) == set(cases[off]) | {target}:
                    labels = ["off", "A" if osc == active[0] else "B", "B" if osc == active[0] else "A", "both"]
                    mapping = dict(zip(labels, (off, first, "move", "both"), strict=True))
                    return {k: cases[v] for k, v in mapping.items()}, mapping, control
    free = unused_sources(doc["settings"])
    if not free or len(original) + 2 > row["capacity"]:
        return None
    control = order(row["id"])[0] % 3
    edges = [(free[0], PAIRS.index((i, control)), LIMIT[control] * .65) for i in active]
    return {"off": original, "A": original + edges[:1], "B": original + edges[1:], "both": original + edges}, {}, control


def assignments(row, doc, args, render, fold):
    chosen = quartet(row, doc)
    if not chosen:
        return []
    graphs, old, control = chosen
    s = doc["settings"]
    a, b = [i for i, on in enumerate(row["inventory"][:3]) if on]
    descriptions = oscillators(s)
    keys = [tuple(descriptions[i, 1:]) for i in (a, b)]
    semantic = {"A": "first" if keys[0] < keys[1] else "second",
                "B": "second" if keys[0] < keys[1] else "first"}
    phrase = midi(row["id"], int(row["id"][:8], 16) % 5)
    patches = {k: doc if old.get(k) == "native" else apply(doc, g) for k, g in graphs.items()}
    patches["repeatA"], patches["repeatB"] = patches["A"], patches["B"]
    swapped = whole_swap(patches["A"], a, b)
    if swapped is not None:
        patches["whole_swap"] = swapped
    audio = dict(zip(patches, render([(row["id"] + "/" + k, d, phrase) for k, d in patches.items()]), strict=True))
    if any(audio[k] is None for k in ("A", "B", "off", "both", "repeatA", "repeatB")):
        return []
    spec = {k: mel(w) for k, w in audio.items() if w is not None}
    noise = max(distance(spec[k], spec["repeat" + k]) for k in ("A", "B"))
    delta = distance(spec["A"], spec["B"])
    swap = distance(spec["A"], spec["whole_swap"]) if "whole_swap" in spec else None
    cache = args.prior / "cache" / (row["id"] + ".pt")
    clap, cached_rows = {}, {}
    if old and cache.is_file():
        pack = load_features(cache)
        if pack["signature"] != args.signature:
            raise ValueError("Prior CLAP cache signature mismatch")
        clap = {r["case"]: r["features"].astype(np.float32).mean(0) for r in pack["records"]}
        if fold == "test":
            cached_rows = {r["case"]:r for r in pack["records"]}
    off = {(s,d) for s,d,_ in graphs["off"]}
    return [{"id": row["id"], "family": row["family"], "fold": fold, "control": ("level","pan","tune")[control],
             "case": k, "label": k, "semantic": semantic.get(k, k), "identifiable_descriptor": keys[0] != keys[1],
             "feature": fingerprint(spec[k]), "clap": clap.get(old.get(k)), "noise": noise,
             "delta": delta, "swap_error": swap, "cached_row":cached_rows.get(old.get(k)),
             "added":{(s,d) for s,d,_ in graphs[k]} - off, "off_edges":off} for k in ("off", "A", "B", "both")]


def score_prior_heads(args, rows, threshold):
    import torch
    from issue198_fit import RouteHead, align_graph, decode, logits_for

    complete = Counter(r["id"] for r in rows if r["cached_row"] is not None)
    cases = [r for r in rows if complete[r["id"]] == 4]
    if not cases:
        return []
    cached = [r["cached_row"] for r in cases]
    results = []
    for family in ("flat", "factored"):
        for seed in (198, 733):
            path = args.prior / f"best-{family}-{seed}.pt"
            if not path.is_file():
                continue
            state = torch.load(path, map_location="cpu", weights_only=True)
            model = RouteHead(cached[0]["features"].shape, factored=family == "factored").to(args.device)
            model.load_state_dict(state["model"])
            paired = defaultdict(dict)
            for row, old, output in zip(cases, cached, logits_for(model, cached, args.device), strict=True):
                pred = align_graph(decode(output, state["threshold"]), old["graph"], old["equivalence"])
                added = {(s,d) for s,d,_ in pred} - row["off_edges"]
                paired[row["id"]][row["case"]] = row, added == row["added"]
            for group in paired.values():
                row, a = group["A"]
                floor = max(threshold, 2 * row["noise"])
                base = {"id":row["id"], "family":row["family"], "fold":"test", "control":row["control"],
                        "features":f"issue198_{family}_{seed}", "labels":"route_endpoints",
                        "paired_correct":a and group["B"][1], "quartet_correct":all(ok for _,ok in group.values()),
                        "measurable":row["delta"] > floor,
                        "swap_equivalent":None if row["swap_error"] is None else row["swap_error"] <= floor,
                        "delta":row["delta"], "repeat_noise":row["noise"]}
                results.append({**base, "panel":"all"})
                if base["measurable"]:
                    results.append({**base, "panel":"measurable"})
    return results


def sharing_patches(row, doc):
    """Balance marginal trace properties by including both orders of each two-trace design."""
    s = doc["settings"]
    sources = unused_sources(s)
    free = partition(s)[2]
    if len(sources) < 2 or len(free) < 2:
        return
    osc = next(i for i, on in enumerate(row["inventory"][:3], 1) if on)
    filt = next(i for i, on in enumerate(row["inventory"][3:], 1) if on)
    rate = (-.5, .25, .75)[order(row["id"])[0] % 3]
    phase = (0., .25, .5)[order(row["id"])[1] % 3]
    shapes = [s["lfos"][i] for i in range(8)]
    second = next((shape for shape in shapes[1:] if shape != shapes[0]), template_settings()["lfos"][0])
    for separation, offset, shift, shape in (("synchronized", 0., 0., shapes[0]),
                                              ("small_rate", .125, 0., shapes[0]),
                                              ("different_trace", .75, .25, second)):
        traces = [(rate, phase, shapes[0]), (rate + offset, (phase + shift) % 1., shape)]
        for direction, independent in product(range(2), (False, True)):
            target = deepcopy(doc)
            settings = target["settings"]
            for source, trace in zip(sources[:2], (traces[direction], traces[1-direction]), strict=True):
                prefix = f"lfo_{source + 1}_"
                settings.update({k: v for k, v in template_settings().items() if k.startswith(prefix)})
                settings.update({prefix + "frequency": trace[0], prefix + "phase": trace[1],
                                 prefix + "sync": 0., prefix + "sync_type": 0.})
                settings["lfos"][source] = deepcopy(trace[2])
            for j, (slot, dest, depth) in enumerate(zip(free[:2], (f"filter_{filt}_cutoff", f"osc_{osc}_level"),
                                                         (.23, .26), strict=True)):
                prefix = f"modulation_{slot}_"
                settings.update({k: v for k, v in template_settings().items() if k.startswith(prefix)})
                settings[prefix + "amount"] = depth
                settings["modulations"][slot-1] = {"source": f"lfo_{sources[int(independent and j == 1)] + 1}",
                                                   "destination": dest}
            yield separation, direction, int(independent), target, sources[:2], free[1]


def sharing(row, doc, args, render, fold):
    groups = defaultdict(list)
    variants = list(sharing_patches(row, doc))
    phrase = midi(row["id"], 0)
    waves = render([(f"{row['id']}/{sep}/{direction}/{label}", patch, phrase)
                    for sep, direction, label, patch, _, _ in variants]) if variants else []
    for (sep, direction, label, _, _, _), audio in zip(variants, waves, strict=True):
        if audio is not None:
            groups[sep].append({"id": row["id"], "family": row["family"], "fold": fold, "separation": sep,
                                "direction": direction, "label": label, "feature": fingerprint(mel(audio))})
    return [row for quartet in groups.values() if len(quartet) == 4 for row in quartet]


def compare_edits(row, doc, predictions, render):
    for sep, direction, truth, patch, sources, slot in sharing_patches(row, doc):
        r = predictions.get((sep, direction, truth))
        if r is None:
            continue
        # Source 1 is anchored to cutoff before editing. Only this source is slowed.
        pred = deepcopy(patch)
        pred["settings"]["modulations"][slot-1]["source"] = f"lfo_{sources[r['prediction']] + 1}"
        target = deepcopy(patch)
        edited_rate = f"lfo_{sources[0]+1}_frequency"
        for candidate in (target, pred):
            candidate["settings"][edited_rate] -= 1.
        phrase = midi(row["id"], 2)
        tag = f"{row['id']}/{sep}/{direction}/{truth}/transfer/"
        waves = render([(tag+k, p, phrase) for k,p in (("target",target),("prediction",pred),("unchanged",patch),("repeat",target))])
        r["edit_recovery"] = None
        if all(w is not None for w in waves):
            ref, output, base, repeat = map(mel, waves)
            floor, effect = distance(ref, repeat), distance(ref, base)
            if effect > max(1e-6, 2 * floor):
                r["edit_recovery"] = 1 - (distance(ref, output) - floor) / (effect - floor)


def run(args, render, progress):
    assignment = args.experiment == "assignments"
    def eligible(r):
        return sum(r["inventory"][:3]) == 2 if assignment else any(r["inventory"][:3]) and any(r["inventory"][3:])
    folds = membership(args, eligible)
    if assignment:
        from issue193_corpus_prepare import read
        args.signature = read(args.prior / "preparation.json")["signature"]
    rows = defaultdict(list)
    count = 0
    progress.set("Render controlled interventions", sum(map(len, folds.values())), 2)
    for fold, members in folds.items():
        for row in members:
            doc = read_preset(args.corpus, row)
            built = (assignments if assignment else sharing)(row, doc, args, render, fold)
            rows[fold].extend(built)
            count += 1
            progress.update(count)
    write_json(args.output / "coverage.json", {f: {"requested": len(m), "accepted_presets": len({r["id"] for r in rows[f]}),
               "cases": len(rows[f])} for f,m in folds.items()})
    if not assignment:
        model = probe(rows["train"], rows["validation"])
        results = []
        progress.set("Score source sharing and its edited sound", len(folds["test"]) + len(folds["confirmation"]), 5)
        for fold in ("test", "confirmation"):
            grouped = defaultdict(dict)
            for r in rows[fold]:
                prediction = int(model.predict(r["feature"][None])[0])
                item = {k:v for k,v in r.items() if k != "feature"}
                item.update(prediction=prediction, correct=prediction == r["label"])
                grouped[r["id"]][r["separation"],r["direction"],r["label"]] = item
                results.append(item)
            for row in folds[fold]:
                if grouped[row["id"]]:
                    compare_edits(row, read_preset(args.corpus, row), grouped[row["id"]], render)
                progress.update(progress.done + 1)
        save_outcomes(args.output, results, ("correct","edit_recovery"), ("fold","separation"))
        return
    noise = [r["noise"] for r in rows["validation"] if r["case"] == "A"]
    if not noise:
        raise ValueError("No complete oscillator quartets in validation")
    threshold = max(1e-6, float(np.quantile(noise, .95)))
    write_json(args.output / "threshold.json", {"validation_repeat_p95": threshold})
    results = []
    feature_arms = (("stereo_mel", "feature", False), ("stereo_mel_matched", "feature", True),
                    ("cached_clap_stereo", "clap", True))
    for (arm, feature, matched), label in product(feature_arms, ("label", "semantic")):
        data = {}
        for fold, items in rows.items():
            complete = Counter(r["id"] for r in items if r[feature] is not None and (not matched or r["clap"] is not None))
            data[fold] = [{**r, "feature":r[feature], "label":r[label]} for r in items
                          if complete[r["id"]] == 4 and (label == "label" or r["identifiable_descriptor"])]
        if min(len(data[f]) for f in ("train","validation")) == 0:
            continue
        model = probe(data["train"], data["validation"])
        for fold in ("test", "confirmation"):
            grouped = defaultdict(dict)
            for r in data[fold]:
                grouped[r["id"]][r["case"]] = (bool(model.predict(r["feature"][None])[0] == r["label"]), r)
            for pair in grouped.values():
                ok, r = pair["A"]
                floor = max(threshold, 2*r["noise"])
                item = {"id":r["id"], "family":r["family"], "fold":fold, "control":r["control"],
                        "features": arm,
                        "labels":label, "paired_correct":ok and pair["B"][0],
                        "quartet_correct":all(v[0] for v in pair.values()), "measurable":r["delta"] > floor,
                        "swap_equivalent":None if r["swap_error"] is None else r["swap_error"] <= floor,
                        "delta":r["delta"], "repeat_noise":r["noise"]}
                results.append({**item, "panel":"all"})
                if item["measurable"]:
                    results.append({**item, "panel":"measurable"})
    results.extend(score_prior_heads(args, rows["test"], threshold))
    save_outcomes(args.output, results, ("paired_correct","quartet_correct","measurable","swap_equivalent"),
                  ("fold","features","labels","control","panel"))
