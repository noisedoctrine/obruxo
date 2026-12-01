"""Render and cache the corpus pilot inputs before starting the training clock."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
import json
from random import Random

import numpy as np
from scipy.io import wavfile
import torch

from frozen_retrieval.encoders import load_adapter, load_checkpoint_lock, resolve_checkpoint
from obruxo_data.hashing import canonical_sha256
from obruxo_data.render.base import FULL_CORPUS_RENDERER_ID
from obruxo_data.render.qa import audio_float32_sha256
from obruxo_training.audit import write_json
from obruxo_training.reconstruction_metrics import MEL_SIZES, _mel, _stft
from obruxo_training.stream import NativeRendererFactory, RenderWorkerPool
from obruxo_training.trainer import atomic_torch_save

from issue174_heads import read_tokens, reduce_grid
from issue193_corpus_data import DIRECT, RATE, SEED, context, insert, midi, parent, read_preset, request, source, strip, variants


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=6)
def preset(corpus, path, identity):
    return read_preset(corpus, {"path": path, "id": identity})


def document(corpus, row):
    return preset(corpus, row["path"], row["id"])


@contextmanager
def renderer(output, workers, *, request_for=request):
    pool = RenderWorkerPool(renderer_factory=NativeRendererFactory(renderer_id=FULL_CORPUS_RENDERER_ID),
                            worker_count=workers, max_jobs=32)
    with (output / "renders.jsonl").open("a", encoding="utf-8") as ledger:
        def render(jobs, *, timeout=90.):
            results = pool.render_many([request_for(doc, perf) for _, doc, perf in jobs], timeout=timeout)
            for (label, _, _), (audio, receipt) in zip(jobs, results, strict=True):
                ledger.write(json.dumps({"label": label, **receipt}, allow_nan=False) + "\n")
                if audio is not None and receipt["qa"]["audio_float32_sha256"] != audio_float32_sha256(audio):
                    raise ValueError(f"Render receipt does not match {label}")
            ledger.flush()
            return [audio for audio, _ in results]

        try:
            yield render
        finally:
            pool.close()


def mel(audio):
    return [np.log1p(np.abs(_stft(audio.T[None], size)[0]) @ _mel(size).T) for size in MEL_SIZES]


def distance(left, right):
    return float(np.mean([np.mean(np.abs(a - b), dtype=np.float64)
                          for a, b in zip(left, right, strict=True)]))


def stereo_features(audio):
    if audio is None:
        return np.zeros((16, 12), dtype=np.float32)
    left, right = audio.T
    signals = np.stack((left, right, (left + right) * .5, (left - right) * .5), axis=1)
    result = []
    for frame in np.array_split(signals, 16):
        energies = np.sqrt(np.mean(frame ** 2, axis=0))
        highs = np.sqrt(np.mean(np.diff(frame, axis=0) ** 2, axis=0))
        peaks = np.max(np.abs(frame), axis=0)
        result.append(np.log1p(32 * np.concatenate((energies, highs, peaks))))
    return np.asarray(result, dtype=np.float32)


def corruption(graph, rng):
    result = dict(graph)
    choices = ["add", "clean"] if not graph else ["add", "remove", "depth", "redirect", "clean"]
    choice = rng.choice(choices)
    leaves = [edge for edge in result if all(parent(other) != edge for other in result)]
    if choice == "depth":
        key = rng.choice(list(result))
        result[key] = -.65 * result[key]
    if choice in ("remove", "redirect"):
        del result[rng.choice(leaves)]
    if choice in ("add", "redirect") and len(result) < 6:
        origins = {source(edge) for edge in result}
        possible = [edge for edge in range(DIRECT) if edge not in result
                    and (len(origins) < 2 or source(edge) in origins)]
        if possible:
            result[rng.choice(possible)] = rng.uniform(-.75, .75)
    return result


def assign(rows, empty_train):
    """Group by author or normalized fallback name, and keep shared patch backgrounds together."""
    aliases = {}
    def group(key):
        while aliases.get(key, key) != key:
            key = aliases[key]
        return key
    identities = {}
    for row in rows:
        name = row["family"]
        other = identities.setdefault(row["identity"], name)
        if group(name) != group(other):
            aliases[group(name)] = group(other)
    grouped = defaultdict(list)
    for row in rows:
        row["family"] = group(row["family"])
        row["graph"] = {int(key): val for key, val in row["graph"].items()}
        grouped[row["family"]].append(row)
    rng = Random(SEED)
    groups = sorted(grouped)
    rng.shuffle(groups)
    routed = [key for key in groups if any(row["graph"] for row in grouped[key])]
    empty = [key for key in groups if key not in routed]
    folds = {"train": [], "dev": [], "test": []}
    # Use similarly sized routed holds, preserve author/identity membership.
    for i, key in enumerate(routed):
        fold = ("dev" if i % 4 == 0 else "test" if i % 4 == 1 else "train")
        folds[fold].extend(grouped[key])
    for i, key in enumerate(empty):
        fold = ("dev" if i % 6 == 0 else "test" if i % 6 == 1 else "train")
        folds[fold].extend(grouped[key])
    for fold, selected in folds.items():
        limit = empty_train if fold == "train" else 16
        active = [row for row in selected if row["graph"]]
        inactive = [row for row in selected if not row["graph"]]
        folds[fold] = active + inactive[:limit]
    return folds


def map_arrays(value, transform):
    if isinstance(value, dict):
        return {key: map_arrays(item, transform) for key, item in value.items()}
    if isinstance(value, list):
        return [map_arrays(item, transform) for item in value]
    return transform(value)


def save_features(path, data):
    atomic_torch_save(path, map_arrays(data, lambda value: torch.from_numpy(value)
                                      if isinstance(value, np.ndarray) else value))


def load_features(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    return map_arrays(data, lambda value: value.numpy() if isinstance(value, torch.Tensor) else value)


def recovered_receipts(output):
    prior = output / "renders-first-preparation.jsonl"
    if not prior.exists():
        return {}
    with prior.open(encoding="utf-8") as ledger:
        return {row["label"]: row["status"] for row in map(json.loads, ledger)}


def prepare_root(args, fold, row, catalog, render, pack, previous):
    counts = Counter()
    identity, graph = row["id"], row["graph"]
    controls = ("original", "repeat", "restored")
    if any(previous.get(f"{identity}/{role}", "accepted") != "accepted" for role in controls):
        return [], {f"{fold}:native_reject": 1}
    original = document(args.corpus, row)
    stripped = strip(original)
    perf = midi(identity, 0)
    source_audio, repeat, restored = render([(f"{identity}/original", original, perf),
                                             (f"{identity}/repeat", original, perf),
                                             (f"{identity}/restored", insert(stripped, graph), perf)])
    if any(audio is None for audio in (source_audio, repeat, restored)):
        return [], {f"{fold}:native_reject": 1}
    ref = mel(source_audio)
    floor, codec_error = distance(ref, mel(repeat)), distance(ref, mel(restored))
    if codec_error > max(5e-7, 2 * floor) or (graph and floor > 5e-5):
        return [], {f"{fold}:roundtrip_reject": 1}
    lfos = context(stripped)
    counts[f"{fold}:accepted:{'active' if graph else 'empty'}"] += 1
    if fold != "train":
        panels = []
        indices = (1, 2) if fold == "dev" else (3, 4)
        for view in indices:
            performance = midi(identity, view)
            reference, easy, gold = render([(f"{identity}/test{view}/native", original, performance),
                                            (f"{identity}/test{view}/empty", stripped, performance),
                                            (f"{identity}/test{view}/codec", insert(stripped, graph), performance)])
            if any(audio is None for audio in (reference, easy, gold)):
                counts[f"{fold}:panel_reject"] += 1
                return [], dict(counts)
            target = mel(reference)
            oracle = distance(target, mel(gold))
            if oracle > max(5e-7, 2 * floor):
                counts[f"{fold}:panel_roundtrip_reject"] += 1
                return [], dict(counts)
            panels.append({"view": view, "mel": target, "no_routes": distance(target, mel(easy)),
                           "oracle": oracle})
        feature, stereo = pack(source_audio)
        return [{**row, "lfos": lfos, "repeat_error": floor, "codec_error": codec_error,
                 "feature": feature, "stereo": stereo, "panels": panels}], dict(counts)

    jobs, generated, accepted = [], [], []
    for view in range(args.views):
        train_label, edit_label = f"{identity}/train{view}", f"{identity}/edit{view}"
        if any(previous.get(label, "accepted") != "accepted" for label in (train_label, edit_label)):
            counts["train:variant_reject"] += 1
            continue
        rng = Random(f"{SEED}:{identity}:{view}:augment")
        base = graph if graph or view % 4 == 0 else rng.choice(catalog)
        target = variants(base, rng, view)
        current = corruption(target, rng)
        performance = midi(identity, view)
        jobs.extend([(train_label, insert(stripped, target), performance),
                     (edit_label, insert(stripped, current), performance)])
        generated.append((view, target, current))
    for offset in range(0, len(jobs), 16):
        results = render(jobs[offset:offset + 16])
        for job_index in range(0, len(results), 2):
            view, target, current = generated[(offset + job_index) // 2]
            audio, feedback = results[job_index:job_index + 2]
            if audio is None or feedback is None:
                counts["train:variant_reject"] += 1
                continue
            feature, stereo = pack(audio)
            accepted.append({"id": identity, "view": view, "graph": target, "current": current,
                             "feature": feature, "stereo": stereo, "lfos": lfos,
                             "feedback": stereo_features(feedback)})
    return accepted, dict(counts)


def prepare(args, scan, render, progress):
    destination = args.output / "inputs.pt"
    if destination.exists():
        return load_features(destination)
    folds = assign(scan["rows"], args.empty_train)
    catalog = [row["graph"] for row in folds["train"] if row["graph"]]
    if not catalog:
        raise RuntimeError("No eligible native routed training presets")
    lock = load_checkpoint_lock(args.checkpoint_root / "checkpoint-lock.json")
    checkpoint, entry, digest = resolve_checkpoint("clap_music", args.checkpoint_root, lock)
    encoder = load_adapter("clap_music", checkpoint, entry, digest, checkpoint_root=args.checkpoint_root,
                           device=args.feature_device)
    temporary = args.output / "clap-input.wav"

    def pack(audio):
        wavfile.write(temporary, RATE, audio)
        grid, tokens = read_tokens(encoder, temporary)
        return reduce_grid(grid, tokens)["temporal"].half().numpy(), stereo_features(audio)

    selected = [(fold, row) for fold, rows in folds.items() for row in rows]
    signature = canonical_sha256({"split": folds, "views": args.views, "clip": FULL_CORPUS_RENDERER_ID,
                                  "checkpoint": digest, "feature_device": args.feature_device})
    root_cache = args.output / "preset-cache"
    root_cache.mkdir(exist_ok=True)
    previous = recovered_receipts(args.output)
    counts = Counter()
    records = {fold: [] for fold in folds}
    progress.set("Qualify source/codec round trips and render training variants", len(selected), 2)
    for index, (fold, row) in enumerate(selected, 1):
        if (args.output / "stop.request").exists():
            raise InterruptedError("Worker stop requested")
        saved = root_cache / f"{row['id']}.pt"
        if saved.exists():
            data = load_features(saved)
            if data["signature"] != signature:
                raise ValueError("Cached preset was prepared under a different run plan")
        else:
            batch, qa = prepare_root(args, fold, row, catalog, render, pack, previous)
            data = {"signature": signature, "records": batch, "qa": qa}
            save_features(saved, data)
        records[fold].extend(data["records"])
        counts.update(data["qa"])
        progress.update(index)
    temporary.unlink(missing_ok=True)
    result = {"records": records, "counts": dict(counts), "checkpoint": digest}
    summary = {name: {"examples": len(group), "presets": len({row["id"] for row in group}),
                      "routed": sum(bool(row["graph"]) for row in group)} for name, group in records.items()}
    save_features(destination, result)
    write_json(args.output / "input-counts.json", {"folds": summary, "qa": dict(counts),
                                                   "scan": scan["counts"], "checkpoint": digest})
    return result
