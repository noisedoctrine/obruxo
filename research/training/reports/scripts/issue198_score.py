"""Score first decoded graphs and their single held-out MIDI renders."""
from collections import Counter, defaultdict
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from obruxo_training.audit import write_json
from issue193_corpus_prepare import distance, mel
from issue198_data import CONTROLS, DEST, PAIRS, SOURCES, apply, read_preset, template_settings
from issue198_fit import align_graph, decode, logits_for, oscillator_set
from issue198_prepare import check_stop, midi


def retrieve(train, test):
    gallery = [row for row in train if row["case"] == "native"]
    if not gallery:
        raise ValueError("No native training presets for retrieval")

    def pack(rows):
        def key(row):
            x = row["features"].astype(np.float32)
            return np.concatenate((x.mean(0), x.std(0)))
        return torch.from_numpy(np.stack([key(row) for row in rows]))

    bank = F.normalize(pack(gallery))
    answers = []
    for start in range(0, len(test), 128):
        nearest = (F.normalize(pack(test[start:start + 128])) @ bank.T).argmax(1)
        answers.extend(gallery[j]["graph"] for j in nearest.tolist())
    return answers, len(gallery)


def metrics(pred, expected, equivalent):
    pred = align_graph(pred, expected, equivalent)
    p = {(s, d): value for s, d, value in pred}
    t = {(s, d): value for s, d, value in expected}
    common = p.keys() & t.keys()
    out = {"truth": len(t), "pred": len(p), "matched": len(common), "exact": int(p.keys() == t.keys()),
           "count": int(len(p) == len(t)), "count_error": abs(len(p) - len(t)),
           "oscillators": int(oscillator_set(expected) == oscillator_set(pred)),
           "depth_error": sum(abs(t[key] - p[key]) for key in common),
           "signed_match": sum((t[key] > 0) == (p[key] > 0) for key in common)}
    if p and t:
        matches = np.array([[(s == a, PAIRS[d][0] == PAIRS[b][0], PAIRS[d][1] == PAIRS[b][1])
                             for a, b in t] for s, d in p])
        i, j = linear_sum_assignment(matches.sum(-1), maximize=True)
        out.update(zip(("source", "component", "control"), matches[i, j].sum(0).tolist(), strict=True))
    return out


def divide(n, d):
    return float(n / d) if d else None


def aggregate(items):
    sums = Counter()
    for item in items:
        sums.update(item)
    p, t, hits = sums["pred"], sums["truth"], sums["matched"]
    return {"n": len(items), "routes": t, "predicted_routes": p, "precision": divide(hits, p),
            "recall": divide(hits, t), "f1": divide(2 * hits, p + t),
            "exact": divide(sums["exact"], len(items)), "count": divide(sums["count"], len(items)),
            "count_mae": divide(sums["count_error"], len(items)),
            "source_recall": divide(sums["source"], t), "component_recall": divide(sums["component"], t),
            "control_recall": divide(sums["control"], t), "oscillator_set": divide(sums["oscillators"], len(items)),
            "depth_mae_on_hits": divide(sums["depth_error"], hits), "sign_accuracy_on_hits": divide(sums["signed_match"], hits)}


def subsets(test):
    result = defaultdict(list)
    for i, row in enumerate(test):
        name = "native" if row["case"] == "native" else "edited"
        result[name].append(i)
        active = [i for i, on in enumerate(row["inventory"][:3]) if on]
        target = oscillator_set(row["graph"])
        if len(active) == 2 and target:
            result["two_oscillators"].append(i)
            result[name + "_two_oscillators"].append(i)
            pattern = "both" if len(target) == 2 else "A" if active[0] in target else "B"
            result["two_oscillators_" + pattern].append(i)
    return result


def feature_predictions(args, records, trained, progress):
    train, test = records["train"], records["test"]
    progress.set("Score first predictions before rendering", len(trained) * 2 + 1, 4)
    baseline, size = retrieve(train, test)
    preds = {"retrieval": baseline}
    progress.update(1)
    for (name, seed), (model, threshold) in trained.items():
        for oracle in (False, True):
            check_stop(args.output)
            key = f"{name}-{seed}" + ("-inventory" if oracle else "")
            preds[key] = [decode(output, threshold) for output in logits_for(model, test, args.device, oracle)]
            progress.update(len(preds), log=True, message=key)
    cases = subsets(test)
    detail, summary = {}, {}
    for label, output in preds.items():
        per_case = [metrics(p, r["graph"], r["equivalence"]) for r, p in zip(test, output, strict=True)]
        detail[label] = per_case
        summary[label] = {key: {**aggregate([per_case[i] for i in ids]),
                                "presets": len({test[i]["id"] for i in ids}),
                                "families": len({test[i]["family"] for i in ids})}
                          for key, ids in cases.items()}
    return preds, detail, summary, cases, size


def paired_intervals(test, detail, cases):
    """Resample held-out families jointly for each paired comparison."""
    result = {}
    policies = [(f"factored-{s}", f"flat-{s}") for s in (198, 733)]
    policies += [(f"{n}-{s}", "retrieval") for n in ("flat", "factored") for s in (198, 733)]
    policies += [(f"{n}-{s}-inventory", f"{n}-{s}") for n in ("flat", "factored") for s in (198, 733)]
    for panel in ("native", "edited", "two_oscillators", "native_two_oscillators", "edited_two_oscillators"):
        groups = defaultdict(list)
        for i in cases.get(panel, ()):
            groups[test[i]["family"]].append(i)
        if len(groups) < 2:
            continue
        rng = np.random.default_rng(198)
        samples = rng.integers(len(groups), size=(2000, len(groups)))
        vectors = {}
        for key, rows in detail.items():
            values = [[sum(rows[i]["matched"] for i in ids), sum(rows[i]["truth"] + rows[i]["pred"] for i in ids),
                       sum(rows[i]["oscillators"] for i in ids), len(ids)] for ids in groups.values()]
            z = np.asarray(values)[samples].sum(1)
            vectors[key] = np.column_stack((2 * z[:, 0] / np.maximum(z[:, 1], 1), z[:, 2] / z[:, 3]))
        result[panel] = {left + " vs " + right: dict(zip(("f1", "oscillator_set"),
                         np.quantile(vectors[left] - vectors[right], [.025, .975], axis=0).T.tolist(), strict=True))
                         for left, right in policies}
    return result


def contrast_scores(test, preds):
    ids = {(r["id"], r["case"]): i for i, r in enumerate(test)}
    result = {}
    for arm, outputs in preds.items():
        counts = defaultdict(Counter)
        for row in test:
            for left, right, kind in row["contrasts"]:
                if row["case"] != left or (row["id"], right) not in ids:
                    continue
                a, b = ids[row["id"], left], ids[row["id"], right]
                reference = lambda i: {d for _, d, _ in test[i]["graph"]}
                predicted = lambda i: {d for _, d, _ in
                                       align_graph(outputs[i], test[i]["graph"], test[i]["equivalence"])}
                l, r, p, q = reference(a), reference(b), predicted(a), predicted(b)
                if not (l ^ r):
                    continue
                counts[kind]["n"] += 1
                counts[kind]["exact_delta"] += (l - r == p - q) and (r - l == q - p)
                counts[kind]["both_exact"] += l == p and r == q
        result[arm] = {key: dict(totals) for key, totals in counts.items()}
    return result


def transfer(args, rows, preds, render, progress):
    blind = [name for name in preds if not name.endswith("-inventory")]
    progress.set("Render each first graph on a different MIDI phrase", len(rows), 5)
    file = args.output / "transfer.jsonl"
    cached = {}
    if file.exists():
        with file.open(encoding="utf-8") as ledger:
            for line in ledger:
                item = json.loads(line)
                cached[item["id"], item["case"]] = item
    failures = progress.failures
    with file.open("a", encoding="utf-8") as ledger:
        for start in range(0, len(rows), 2):
            check_stop(args.output)
            pending, jobs = [], []
            for i in range(start, min(len(rows), start + 2)):
                row = rows[i]
                identity, case = row["id"], row["case"]
                if (identity, case) in cached:
                    continue
                source = read_preset(args.corpus, row)
                style = (row["style"] + 1) % 5
                performance = midi(identity, style + 5)
                truth = source if case == "native" else apply(source, [tuple(e) for e in row["graph"]])
                patches = {"reference": truth, "repeat": truth, "off": apply(source, [])}
                invalid = []
                for label in blind:
                    graph = preds[label][i]
                    if len(graph) > row["capacity"]:
                        invalid.append(label)
                        continue
                    patches[label] = apply(source, graph)
                for label, patch in patches.items():
                    jobs.append((f"transfer/{identity}/{case}/{label}", patch, performance))
                pending.append((row, patches, invalid))
            waves = iter(render(jobs) if jobs else ())
            for row, patches, invalid in pending:
                clips = {label: next(waves) for label in patches}
                rejected = [label for label, wav in clips.items() if wav is None]
                failures += len(rejected) + len(invalid)
                target = clips.pop("reference")
                deltas = {}
                if target is not None:
                    ref = mel(target)
                    deltas = {label: distance(ref, mel(wav)) for label, wav in clips.items() if wav is not None}
                item = {"id": row["id"], "case": row["case"], "errors": deltas,
                        "render_failed": rejected, "invalid": invalid}
                ledger.write(json.dumps(item, allow_nan=False) + "\n")
                ledger.flush()
                cached[row["id"], row["case"]] = item
            progress.failures = failures
            done = min(start + 2, len(rows))
            progress.update(done, log=done % 100 == 0)
    return [cached[r["id"], r["case"]] for r in rows], blind


def audio_summary(rows, values, blind, cases):
    result = {}
    for panel, ids in cases.items():
        shared = []
        for i in ids:
            e = values[i]["errors"]
            if all(k in e for k in ("repeat", "off", *blind)) and e["off"] > max(1e-6, 2 * e["repeat"]):
                shared.append((i, e))
        result[panel] = {"n_audible_complete": len(shared), "n_total": len(ids), "arms": {}}
        for label in blind:
            errors = [e[label] for _, e in shared]
            recovery = [1 - (e[label] - e["repeat"]) / (e["off"] - e["repeat"]) for _, e in shared]
            result[panel]["arms"][label] = {"n_renders": sum(label in values[i]["errors"] for i in ids),
                "median_recovery": float(np.median(recovery)) if recovery else None,
                "median_spectral_error": float(np.median(errors)) if errors else None}
    return result


def inventory(args):
    records = []
    schema = template_settings()
    for key, value in sorted(schema.items()):
        if key == "modulations":
            for slot in range(len(value)):
                for field in ("source", "destination", "line_mapping"):
                    records.append({"field": f"modulations.{slot + 1}.{field}", "conditional": field != "line_mapping",
                                    "fixed": "preserve out-of-scope slots", "choices":
                                        ([""] + [f"lfo_{i + 1}" for i in range(SOURCES)] if field == "source" else
                                         ["", *DEST] if field == "destination" else None)})
        else:
            records.append({"field": key, "conditional": key.startswith("modulation_") and key.endswith("_amount"),
                            "fixed": "source preset or reset to neutral when replacing editable route",
                            "ranges": dict(zip(CONTROLS, (.39, .31, .11, .34, .26), strict=True))
                                      if key.startswith("modulation_") and key.endswith("_amount") else None})
    with (args.output / "controls.jsonl").open("w", encoding="utf-8") as out:
        for arm in ("flat", "factored"):
            for record in records:
                extra = {"version": arm, "status": "conditional" if record["conditional"] else "fixed",
                         "output": "shared across eight learned route slots" if record["conditional"] else 0,
                         "supervision": "set matching with routing labels" if record["conditional"] else None}
                out.write(json.dumps({**record, **extra}) + "\n")


def score(args, records, trained, render, progress):
    test = records["test"]
    preds, detail, graph, cases, gallery_size = feature_predictions(args, records, trained, progress)
    report = {"graph": graph, "family_intervals": paired_intervals(test, detail, cases),
              "controlled_changes": contrast_scores(test, preds), "retrieval_gallery": gallery_size}
    write_json(args.output / "graph-results.json", report)
    write_json(args.output / "predictions.json", [{"id": row["id"], "family": row["family"], "case": row["case"],
               "truth": row["graph"], "inventory": row["inventory"], "first_graphs": {key: val[i] for key, val in preds.items()}}
              for i, row in enumerate(test)])
    inventory(args)
    audio, blind = transfer(args, test, preds, render, progress)
    report["transfer"] = audio_summary(test, audio, blind, cases)
    write_json(args.output / "results.json", report)

    from issue198_report import report_files
    report_files(args.output)
