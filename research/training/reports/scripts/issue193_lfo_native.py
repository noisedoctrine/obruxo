"""Native Vital comparison for one known LFO-to-filter connection."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from random import Random
import re

import numpy as np
from scipy.signal import resample_poly
import torch

from obruxo_data.hashing import canonical_sha256
from obruxo_training.audit import write_json
from obruxo_training.lfo_bank import curve_to_lfo, sample_lfo

from issue193_corpus_data import midi, schema
from issue193_corpus_prepare import distance, load_features, mel, save_features
from issue193_lfo_heads import descriptor
from issue193_wide_prepare import document


CUTOFF = re.compile(r"filter_([12])_cutoff\Z")
LFO = re.compile(r"lfo_([1-8])\Z")
SIZES = {"train": 160, "dev": 40, "test": 60}


def active(settings):
    return [(i, row) for i, row in enumerate(settings["modulations"], 1)
            if row["source"] and row["destination"] and settings[f"modulation_{i}_amount"]
            and not settings[f"modulation_{i}_bypass"]]


def one_filter(settings):
    routes = active(settings)
    for i, route in routes:
        target, lfo = CUTOFF.fullmatch(route["destination"]), LFO.fullmatch(route["source"])
        if not (target and lfo and settings[f"filter_{target[1]}_on"]):
            continue
        if sum(r["source"] == route["source"] for _, r in routes) != 1:
            continue
        if any(r["destination"].startswith(route["source"] + "_")
               or r["destination"] in (f"modulation_{i}_amount", f"modulation_{i}_power") for _, r in routes):
            continue
        return i, int(lfo[1]), int(target[1])
    return None


def free_connection(settings):
    routes = settings["modulations"]
    free_slot = next((i for i, route in enumerate(routes, 1) if not route["source"] and
                     all(not r["destination"].startswith(f"modulation_{i}_") for r in routes)), None)
    unused = next((i for i in range(1, 9) if all(r["source"] != f"lfo_{i}" and
                   not r["destination"].startswith(f"lfo_{i}_") for r in routes)), None)
    cutoff = next((i for i in (1, 2) if settings[f"filter_{i}_on"] and
                   30 <= settings[f"filter_{i}_cutoff"] <= 100 and
                   all(r["destination"] != f"filter_{i}_cutoff" for _, r in active(settings))), None)
    return (free_slot, unused, cutoff) if all((free_slot, unused, cutoff)) else None


def plan(args, candidates, bank):
    donors = {key: {} for key in SIZES}
    hosts = {key: [] for key in SIZES}
    untouched = []
    seen = set()
    fitted = {row["curve_sha256"] for row in bank.to_dict()["bank"]["fitted_rows"]}
    # Reserve curve identities for the strongest fold that contains a routed source.
    order = {"test": 0, "dev": 1, "train": 2}
    for row in sorted(candidates, key=lambda r: (order[r["fold"]], r["id"])):
        original = document(args.corpus, row)
        settings = original["settings"]
        route = one_filter(settings)
        if route and row["fold"] == "test":
            untouched.append({**row, "route": list(route), "native": "untouched"})
        spare = free_connection(settings)
        if spare:
            hosts[row["fold"]].append({**row, "route": list(spare), "native": "controlled"})
        used = {int(lfo[1]) for _, edge in active(settings) if (lfo := LFO.fullmatch(edge["source"]))}
        for slot in sorted(used):
            shape = settings["lfos"][slot - 1]
            try:
                values = sample_lfo(shape)
            except ValueError:
                continue
            identifier = canonical_sha256(values.tolist())
            # Keep a usable range and avoid exact bank-fitting overlaps on evaluation folds.
            if np.ptp(values) < .13 or identifier in seen or (row["fold"] != "train" and identifier in fitted):
                continue
            seen.add(identifier)
            donors[row["fold"]][identifier] = shape
    selected = []
    for fold, rows in hosts.items():
        rng = Random(f"issue193-lfo:{fold}")
        rng.shuffle(rows)
        unique, aliases, groups = [], [], set()
        for row in rows:
            (aliases if row["group"] in groups else unique).append(row)
            groups.add(row["group"])
        shapes = list(donors[fold].items())
        rng.shuffle(shapes)
        if not shapes:
            raise ValueError(f"No native curve donors in {fold}")
        for index, row in enumerate((unique + aliases)[:SIZES[fold]]):
            identifier, shape = shapes[index % len(shapes)]
            selected.append({**row, "shape_hash": identifier, "shape": shape,
                             "depth": (.19, .25, .31)[index % 3],
                             "rate": (-.25, 0., .25, .5)[index % 4],
                             "phase": (0., .125, .25)[index % 3]})
    return {"rows": selected + untouched,
            "controlled_hosts": {k:len(v) for k,v in hosts.items()},
            "curve_donors": {k:len(v) for k,v in donors.items()},
            "untouched_candidates": len(untouched)}


def prepare_document(args, row):
    original = deepcopy(document(args.corpus, row))
    settings = original["settings"]
    slot, lfo, filter_ = row["route"]
    prefix = f"lfo_{lfo}_"
    if row["native"] == "controlled":
        defaults = schema().template()["settings"]
        settings.update({k: defaults[k] for k in defaults if k.startswith(prefix)})
        settings.update({prefix + "sync": 0., prefix + "sync_type": 0.,
                         prefix + "frequency": row["rate"], prefix + "phase": row["phase"]})
        settings["lfos"][lfo - 1] = row["shape"]
        route = f"modulation_{slot}_"
        settings.update({k: defaults[k] for k in defaults if k.startswith(route)})
        settings[route + "amount"] = float(np.float32(row["depth"]))
        settings[route + "bipolar"] = 1.
        settings["modulations"][slot - 1] = {"source": f"lfo_{lfo}", "destination": f"filter_{filter_}_cutoff"}
    return original


def with_curve(document, slot, values, code=False):
    out = deepcopy(document)
    out["settings"]["lfos"][slot - 1] = curve_to_lfo(values, name="W8D16" if code else "97-point grid")
    return out


def mute(document, route):
    out = deepcopy(document)
    out["settings"][f"modulation_{route}_amount"] = 0.
    return out


def modulation_context(original, route):
    slot, lfo, filter_ = route
    s = original["settings"]
    prefix = f"lfo_{lfo}_"
    return np.asarray([s[prefix + "frequency"] / 8, s[prefix + "phase"], s[prefix + "sync"] / 4,
                       s[prefix + "sync_type"] / 6, s[f"modulation_{slot}_amount"],
                       s[f"modulation_{slot}_bipolar"], s[f"filter_{filter_}_cutoff"] / 136,
                       s[f"filter_{filter_}_resonance"]], dtype=np.float32)


@torch.no_grad()
def features(wave, model, info):
    mono = resample_poly(wave.mean(axis=1), 160, 147).astype(np.float32)
    mono = np.pad(mono[:144000], (0, max(0, 144000-len(mono))))
    prediction = model({"audio": torch.from_numpy(mono)[None, None]})
    return torch.cat((descriptor(prediction["latent"])[0], torch.from_numpy(info))).numpy()


def waveform_score(original, muted, grid, code):
    if original is None or muted is None:
        return None
    target = mel(original)
    no_route = distance(target, mel(muted))
    floor = max(1e-5, .01 * float(np.mean([value.mean() for value in target])))
    return {"mel": target, "muted_error": no_route, "audible": no_route > floor,
            "grid_oracle": distance(target, mel(grid)) if grid is not None else None,
            "code_oracle": distance(target, mel(code)) if code is not None else None}


def collect_case(args, row, model, bank, render):
    original = prepare_document(args, row)
    slot, lfo, _ = row["route"]
    try:
        target = sample_lfo(original["settings"]["lfos"][lfo - 1]).astype(np.float32)
    except ValueError:
        return [], "invalid LFO curve"
    views = (0, 1) if row["fold"] == "train" else (0, 2, 3)
    muted = mute(original, slot)
    # Preserve original shapes in every observation; oracle renders are separate controls.
    info = modulation_context(original, row["route"])
    prefix = row["native"] + "/" + row["id"]
    if row["fold"] == "train":
        accepted = []
        jobs = [(f"{prefix}/input/{i}", original, midi(row["id"], i)) for i in views]
        for wave in render(jobs):
            if wave is not None:
                accepted.append({"id": row["id"], "family": row["group"], "target": target,
                                 "features": features(wave, model, info)})
        return accepted, None if accepted else "source rejected"
    ground = render([(f"{prefix}/input", original, midi(row["id"], 0))])[0]
    if ground is None:
        return [], "source rejected"
    codes, _ = bank.encode(target)
    code = bank.decode(codes)[0]
    altered = (original, muted, with_curve(original, lfo, target), with_curve(original, lfo, code, code=True))
    panels = []
    for view in views[1:]:
        audio = render([(f"{prefix}/{label}/{view}", doc, midi(row["id"], view)) for label, doc in
                        zip(("source", "mute", "grid", "code"), altered, strict=True)])
        panel = waveform_score(*audio)
        if panel is None:
            return [], "source or muted transfer rejected"
        panels.append({"view": view, **panel})
    return [{"id": row["id"], "family": row["group"], "target": target, "native": row["native"],
             "route": row["route"], "features": features(ground, model, info), "panels": panels}], None


def collect(args, candidates, model, bank, render, progress):
    cache = args.output / "native-cache"
    cache.mkdir(exist_ok=True)
    manifest_path = args.output / "native-plan.pt"
    if manifest_path.exists():
        manifest = load_features(manifest_path)
    else:
        manifest = plan(args, candidates, bank)
        save_features(manifest_path, manifest)
    groups = {key: [] for key in ("train", "dev", "test", "untouched")}
    qa = Counter()
    progress.set("Qualify native Vital shapes and cache frozen features", len(manifest["rows"]), 1)
    for i, row in enumerate(manifest["rows"], 1):
        if (args.output / "stop.request").exists():
            raise InterruptedError("Worker stop requested")
        store = cache / f"{row['id']}-{row['native']}.pt"
        if store.exists():
            entry = load_features(store)
        else:
            data, rejection = collect_case(args, row, model, bank, render)
            entry = {"data": data, "reject": rejection}
            save_features(store, entry)
        group = row["fold"] if row["native"] == "controlled" else "untouched"
        groups[group].extend(entry["data"])
        if entry["reject"]:
            qa[f"{group}:{entry['reject']}"] += 1
        progress.update(i)
    summary = {key: {"examples": len(value), "roots": len({r["id"] for r in value}),
                     "families": len({r["family"] for r in value}),
                     "audible_roots": sum(any(p["audible"] for p in r.get("panels", [])) for r in value)}
               for key, value in groups.items()}
    summary["available"] = {k: v for k, v in manifest.items() if k != "rows"}
    summary["rejections"] = dict(qa)
    write_json(args.output / "native-qualification.json", summary)
    return manifest, groups, summary


@torch.no_grad()
def test_native(args, groups, manifest, model_runs, bank, render, progress):
    cases, routes = [], {}
    for row in manifest["rows"]:
        routes[row["id"], row["native"]] = row
    count = sum(len(groups[key]) for key in ("test", "untouched"))
    progress.set("Score paired hard-decoded curves on unseen Vital MIDI", count, 5)
    for index, row in enumerate(groups["test"] + groups["untouched"], 1):
        if (args.output / "stop.request").exists():
            raise InterruptedError("Worker stop requested")
        record = routes[row["id"], row["native"]]
        original = prepare_document(args, record)
        features_in = torch.from_numpy(row["features"])[None]
        predictions = {f"{kind}:{seed}": run.model.native_curves(features_in, bank)[0]
                       for (kind, seed), run in model_runs.items()}
        for panel in row["panels"]:
            view = panel["view"]
            options = [(f"{row['id']}/{view}/{name}", with_curve(original, row["route"][1], curve, name.startswith("code")),
                        midi(row["id"], view)) for name, curve in predictions.items()]
            scores = render(options)
            for (name, curve), wave in zip(predictions.items(), scores, strict=True):
                values = {k: v for k, v in panel.items() if k != "mel"}
                cases.append({"id": row["id"], "family": row["family"], "cohort": row["native"], "arm": name, **values,
                              "native_error": distance(panel["mel"], mel(wave)) if wave is not None else None,
                              "curve_mae": float(np.mean(np.abs(curve - row["target"])))})
        progress.update(index)
    return cases


def provenance(path):
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
