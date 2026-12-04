"""Controlled, family-matched Vital interventions for destination and shape probes."""

from collections import Counter
from copy import deepcopy
from itertools import combinations
from random import Random

import numpy as np

from issue193_corpus_data import midi, schema, strip
from issue193_corpus_prepare import distance, mel, read, renderer, save_features, load_features
from issue193_lfo_native import active
from issue193_wide_data import family, load_document, request
from obruxo_data.hashing import canonical_sha256
from obruxo_training.audit import write_json
from obruxo_training.lfo_bank import curve_to_lfo, sample_lfo

LABELS = ("off", "cutoff", "pitch", "volume")
SIZES = {"train": 600, "dev": 150, "test": 250}
FOLDS = {"train": "train", "validation": "dev", "test": "test"}
POINTS = np.linspace(0, 1, 97)
RAMPS = {"rising": POINTS.tolist(), "falling": (1 - POINTS).tolist()}
DEPTH = {"cutoff": .24, "pitch": .04, "volume": .30}
WINDOW = 132300


def surface(settings):
    routes = settings["modulations"]
    slots = [i for i, edge in enumerate(routes, 1) if not edge["source"] and
             all(not row["destination"].startswith(f"modulation_{i}_") for row in routes)]
    lfo = next((i for i in range(1, 9) if all(row["source"] != f"lfo_{i}" and
                not row["destination"].startswith(f"lfo_{i}_") for row in routes)), None)
    cutoff = next((f"filter_{i}_cutoff" for i in (1, 2) if settings[f"filter_{i}_on"]), None)
    osc = next((i for i in (1, 2, 3) if settings[f"osc_{i}_on"] and settings[f"osc_{i}_level"] > 0), None)
    if not slots or lfo is None or cutoff is None or osc is None:
        return None
    return {"slots": slots[:2], "lfo": lfo, "targets": {"cutoff": cutoff, "pitch": f"osc_{osc}_tune",
                                                      "volume": f"osc_{osc}_level"}}


def donor_curves(settings):
    for _, edge in active(settings):
        source = edge["source"]
        if source in {f"lfo_{i}" for i in range(1, 9)}:
            try:
                samples = sample_lfo(settings["lfos"][int(source[-1]) - 1])
            except ValueError:
                continue
            if np.ptp(samples) >= .15:
                yield samples.tolist()


def plan(args, progress):
    members = [r for r in read(args.snapshot / "members.json")["records"] if r["static_eligible"]]
    progress.set("Screen corpus eligibility", len(members), 1)
    seen, candidates = set(), []
    donors = {fold: {} for fold in SIZES}
    counts = Counter()
    for index, member in enumerate(sorted(members, key=lambda r: -list(FOLDS).index(r["split"])), 1):
        identity = member["identity"]
        if identity["state"] in seen:
            continue
        seen.add(identity["state"])
        fold = FOLDS[member["split"]]
        row = {"id": identity["state"], "digest": identity["raw"], "path": member["relative_path"], "fold": fold}
        try:
            doc = load_document(args.corpus, row)
            target = surface(doc["settings"])
            for curve in donor_curves(doc["settings"]):
                donors[fold][canonical_sha256(curve)] = curve
            name, _ = family(doc, row["path"])
            background = canonical_sha256(strip(doc)["settings"])
        except (ValueError, OSError, TypeError, KeyError) as error:
            counts[type(error).__name__] += 1
            continue
        candidates.append({**row, "name": name, "background": background, "surface": target})
        progress.update(index)
    # Join both forms of lineage transitively, including records that fail the route screen.
    parents = {}

    def root(key):
        while key in parents:
            key = parents[key]
        return key

    for row in candidates:
        name, state = root(("name", row["name"])), root(("state", row["background"]))
        if name != state:
            parents[state] = name
    history = load_features(args.prior_run / "native-plan.pt")["rows"]
    previous = {row["id"] for row in history}
    previous_groups = {root(("name", row["name"])) for row in candidates if row["id"] in previous}
    selected_groups = set()
    eligible = {fold: [] for fold in SIZES}
    for fold in reversed(SIZES):
        rng = Random(f"195/{fold}")
        rows = [row for row in candidates if row["fold"] == fold]
        rng.shuffle(rows)
        local = set()
        for row in rows:
            group = root(("name", row["name"]))
            if group in selected_groups or group in local or not row["surface"]:
                continue
            if group in previous_groups and fold == "test":
                continue
            local.add(group)
            row["group"] = canonical_sha256(list(group))
            row["seen_in_prior_lfo"] = group in previous_groups
            eligible[fold].append(row)
        selected_groups.update(root(("name", row["name"])) for row in rows)
    counts.update({f"{fold}_eligible": len(rows) for fold, rows in eligible.items()})
    total = sum(map(len, eligible.values()))
    # Reserve a proportional panel from eligible snapshot training families unseen in the old LFO runs.
    # Reserved snapshot test and validation roots never move into the training panel.
    for fold, fraction in (("test", .25), ("dev", .15)):
        need = max(0, min(SIZES[fold], round(total * fraction)) - len(eligible[fold]))
        available = [row for row in eligible["train"] if not row["seen_in_prior_lfo"]]
        selected = {row["id"] for row in available[:need]}
        eligible[fold].extend(row for row in eligible["train"] if row["id"] in selected)
        eligible["train"] = [row for row in eligible["train"] if row["id"] not in selected]
    seen_curves = set()
    groups = {fold: [] for fold in SIZES}
    for fold in reversed(SIZES):
        rng = Random(f"195-curves/{fold}")
        pool = {}
        for key, curve in sorted(donors[fold].items()):
            if key not in seen_curves:
                pool[key] = curve
        seen_curves.update(pool)
        shapes = list(pool.values())
        rng.shuffle(shapes)
        if len(shapes) < 4:
            raise ValueError(f"Fewer than four distinct corpus curves in {fold}")
        anchors, swaps = shapes[::2], shapes[1::2]
        for row in eligible[fold][:SIZES[fold]]:
            idx = len(groups[fold])
            row.update(anchor=anchors[idx % len(anchors)], swap=swaps[idx % len(swaps)],
                       phase=rng.choice((0., .125, .25)), rate=rng.choice((-.25, .25, .75)),
                       strength=rng.choice((.7, 1., 1.35)))
            groups[fold].append(row)
    return {"counts": dict(counts), "groups": groups}


def patch(doc, row, shape, labels, depths):
    candidate = deepcopy(doc)
    settings = candidate["settings"]
    port = row["surface"]
    prefix = f"lfo_{port['lfo']}_"
    defaults = schema().template()["settings"]
    settings.update({k: v for k, v in defaults.items() if k.startswith(prefix)})
    settings.update({prefix + "sync": 0., prefix + "sync_type": 0., prefix + "frequency": row["rate"],
                     prefix + "phase": row["phase"]})
    settings["lfos"][port["lfo"] - 1] = curve_to_lfo(shape)
    for slot, label in zip(port["slots"], labels):
        route = f"modulation_{slot}_"
        settings.update({k: v for k, v in defaults.items() if k.startswith(route)})
        settings[route + "amount"] = float(np.float32(depths[label] * row["strength"]))
        settings[route + "bipolar"] = 1.
        settings["modulations"][slot - 1] = {"source": f"lfo_{port['lfo']}",
                                             "destination": port["targets"][label]}
    return candidate


def jobs_for(row, doc, panel, depths):
    anchor = row["anchor"]
    if panel in ("core", "midi"):
        view = 0 if panel == "core" else 2
        specs = [(label, anchor, () if label == "off" else (label,), view) for label in LABELS]
    elif panel == "shape":
        specs = [(label, row["swap"], (label,), 0) for label in LABELS[1:]]
        specs += [(label, curve, ("cutoff",), 0) for label, curve in RAMPS.items()]
    elif panel == "pair":
        specs = [("+".join(pair), anchor, pair, 0) for pair in combinations(LABELS[1:], 2)]
    else:
        specs = [("off", anchor, (), 0)]
    return [(f"{row['id']}/{panel}/{name}", patch(doc, row, shape, labels, depths), midi(row["id"], view))
            for name, shape, labels, view in specs]


def stats(wave):
    mono = wave[:WINDOW].mean(axis=1)
    mono = np.pad(mono, (0, WINDOW - len(mono)))
    spectra = [x[0] for x in mel(mono[:, None])]
    spectrogram = spectra[0]
    frames = np.array_split(spectrogram, 24)
    ordered = np.asarray([part.mean(0) for part in frames], dtype=np.float32)
    energy = np.asarray([np.sqrt(np.mean(frame ** 2)) for frame in np.array_split(mono, 24)])
    brightness = (ordered @ np.linspace(0, 1, ordered.shape[1])) / (ordered.sum(axis=1) + 1e-6)
    pitch = []
    for segment in np.array_split(mono, 24):
        fft = np.fft.rfft(segment - segment.mean(), n=16384)
        ac = np.fft.irfft(abs(fft)**2)
        candidates = np.flatnonzero((ac[54:980] > ac[53:979]) & (ac[54:980] >= ac[55:981])) + 54
        peaks = candidates[ac[candidates] >= .85 * ac[candidates].max()] if len(candidates) else []
        pitch.append(np.log2(44100 / peaks[0]) if len(peaks) and ac[0] > 1e-9 else 0)
    cues = np.column_stack((pitch, np.log1p(32 * energy), brightness)).astype(np.float32)
    return mono, spectra, ordered, cues


def calibrate(args, rows, render):
    depths = dict(DEPTH)
    receipt = []
    for row in rows[:8]:
        doc = load_document(args.corpus, row)
        clips = render(jobs_for(row, doc, "core", depths))
        if any(wave is None for wave in clips):
            continue
        spectra = [mel(wave[:WINDOW].mean(axis=1, keepdims=True)) for wave in clips]
        receipt.append({name: distance(spectra[0], metrics) for name, metrics in zip(LABELS[1:], spectra[1:])})
    if len(receipt) < 3:
        raise RuntimeError("Fewer than three complete calibration quartets")
    medians = {name: float(np.median([row[name] for row in receipt])) for name in depths}
    typical = float(np.median(list(medians.values())))
    if typical <= 0:
        raise RuntimeError("Calibration had no measurable interventions")
    for name in depths:
        depths[name] *= float(np.clip(typical / max(medians[name], 1e-8), .5, 2.))
    return {"depths": depths, "recorded_distances": receipt, "medians": medians}


def subset(groups, limit):
    full = [(fold, row) for fold, rows in groups.items() for row in rows]
    return {row["id"] for _, row in sorted(full, key=lambda x: canonical_sha256([x[1]["id"], limit]))[:limit]}


def collect(args, manifest, encoders, progress):
    cache = args.output / "bank"
    cache.mkdir(exist_ok=True)
    groups = manifest["groups"]
    count = sum(map(len, groups.values()))
    pair_groups = {fold: [r for r in rows if len(r["surface"]["slots"]) == 2] for fold, rows in groups.items()}
    panels = {"repeat": subset(groups, 100), "shape": subset(groups, 200),
              "midi": subset(groups, 200), "pair": subset(pair_groups, 100)}
    with renderer(args.output, args.workers, request_for=request) as render:
        cal_path = args.output / "calibration.json"
        if not cal_path.exists():
            progress.set("Calibrate intervention depths on training patches", min(8, len(groups["train"])), 2)
            write_json(cal_path, calibrate(args, groups["train"], render))
            progress.update(min(8, len(groups["train"])))
        depths = read(cal_path)["depths"]
        # Complete the reusable bank before the more expensive transfer panels.
        for stage, passes in ((3, ("core", "repeat")), (4, ("shape", "midi", "pair"))):
            target = count + len(panels["repeat"]) if stage == 3 else sum(len(panels[p]) for p in passes)
            progress.set("Render and encode matched quartets" if stage == 3 else "Render and encode transfer panels", target, stage)
            completed = 0
            for panel in passes:
                for row in (row for rows in groups.values() for row in rows
                            if panel == "core" or row["id"] in panels[panel]):
                    if (args.output / "stop.request").exists():
                        raise InterruptedError("Worker stop requested")
                    path = cache / f"{row['id']}-{panel}.pt"
                    if not path.exists():
                        doc = load_document(args.corpus, row)
                        jobs = jobs_for(row, doc, panel, depths)
                        waves = render(jobs)
                        features = {}
                        for job, wave in zip(jobs, waves, strict=True):
                            if wave is None:
                                progress.failures += 1
                                continue
                            label = job[0].rsplit("/", 1)[-1]
                            mono, spectra, mel_grid, cues = stats(wave)
                            data = {"mel": mel_grid, "cues": cues, "spectrum": spectra}
                            if panel != "repeat":
                                data.update(encoders(mono))
                            features[label] = data
                        save_features(path, features)
                    else:
                        progress.failures += len(jobs_for_names(panel)) - len(load_features(path))
                    completed += 1
                    progress.update(completed, log=completed % 50 == 0)


def jobs_for_names(panel):
    return {"core": LABELS, "midi": LABELS, "repeat": ("off",),
            "shape": (*LABELS[1:], *RAMPS), "pair": tuple(combinations(LABELS[1:], 2))}[panel]
