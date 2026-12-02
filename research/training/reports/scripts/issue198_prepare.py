"""Render matched native inputs and cache frozen audio features."""
from collections import Counter

import numpy as np
from scipy.io import wavfile

from frozen_retrieval.encoders import load_adapter, load_checkpoint_lock, resolve_checkpoint
from obruxo_data.hashing import canonical_sha256
from obruxo_training.audit import write_json

from issue174_heads import read_tokens, reduce_grid
from issue193_corpus_data import RATE, midi, request
from issue193_corpus_prepare import load_features, save_features, stereo_features
from issue198_data import apply, equivalences, read_preset, variants


def check_stop(output):
    if (output / "stop.request").exists():
        raise InterruptedError("Stop requested")


def prepare(args, folds, render, progress):
    cache = args.output / "cache"
    cache.mkdir(exist_ok=True)
    lock = load_checkpoint_lock(args.checkpoint_root / "checkpoint-lock.json")
    checkpoint, entry, digest = resolve_checkpoint("clap_music", args.checkpoint_root, lock)
    selected = [(fold, row) for fold, rows in folds.items() for row in rows]
    signature = canonical_sha256({"folds": folds, "checkpoint": digest, "version": 1})
    manifest = args.output / "preparation.json"
    write_json(manifest, {"signature": signature, "checkpoint": digest,
                          "planned_presets": {name: len(rows) for name, rows in folds.items()}})
    encoder = None
    temp = args.output / "feature-input.wav"

    def features(audio):
        nonlocal encoder
        if encoder is None:
            encoder = load_adapter("clap_music", checkpoint, entry, digest,
                                   checkpoint_root=args.checkpoint_root, device=args.feature_device)
        wavfile.write(temp, RATE, audio)
        grid, tokens = read_tokens(encoder, temp)
        temporal = reduce_grid(grid, tokens)["temporal"].float().numpy()
        # Preserve stereo envelope information alongside CLAP's mono time tokens.
        stereo = stereo_features(audio)
        indices = np.round(np.linspace(0, len(stereo) - 1, len(temporal))).astype(int)
        return np.concatenate((temporal, stereo[indices]), axis=-1).astype(np.float16)

    progress.set("Render native and controlled presets and extract CLAP features", len(selected), 2)
    records = {fold: [] for fold in folds}
    totals = Counter()
    for start in range(0, len(selected), 4):
        check_stop(args.output)
        jobs, pending = [], []
        chunk = selected[start:start + 4]
        outputs = {}
        for fold, row in chunk:
            path = cache / (row["id"] + ".pt")
            if path.exists():
                items = load_features(path)
                if items["signature"] != signature:
                    raise ValueError(f"Cache input mismatch for {row['id']}")
                outputs[row["id"]] = items
                continue
            doc = read_preset(args.corpus, row)
            cases, contrasts = variants(row, doc)
            equivalent = equivalences(doc)
            style = int(row["id"][:8], 16) % 5
            phrase = midi(row["id"], style)
            for label, graph in cases.items():
                jobs.append((f"{fold}/{row['id']}/{label}", doc if label == "native" else apply(doc, graph), phrase))
            pending.append((path, row, cases, contrasts, equivalent, style))
        waves = iter(render(jobs) if jobs else ())
        for path, row, cases, contrasts, equivalent, style in pending:
            built, failed = [], 0
            for label, graph in cases.items():
                audio = next(waves)
                if audio is None:
                    failed += 1
                    continue
                built.append({**row, "case": label, "graph": [list(edge) for edge in graph],
                              "equivalence": equivalent, "style": style, "features": features(audio),
                              "contrasts": [list(x) for x in contrasts]})
            items = {"signature": signature, "records": built, "failed": failed}
            save_features(path, items)
            outputs[row["id"]] = items
        for fold, row in chunk:
            items = outputs[row["id"]]
            records[fold].extend(items["records"])
            totals[fold] += items["failed"]
        progress.failures = sum(totals.values())
        done = start + len(chunk)
        progress.update(done, log=done % 100 == 0)
    temp.unlink(missing_ok=True)
    summary = {fold: {"rows": len(items), "native": sum(r["case"] == "native" for r in items),
                      "presets": len({r["id"] for r in items}), "families": len({r["family"] for r in items}),
                      "native_routed": sum(r["case"] == "native" and bool(r["graph"]) for r in items),
                      "dual_oscillator": sum(sum(r["inventory"][:3]) > 1 for r in items),
                      "rejected_renders": totals[fold]} for fold, items in records.items()}
    write_json(args.output / "data-summary.json", summary)
    print(summary, flush=True)
    if any(not items for items in records.values()):
        raise ValueError(f"At least one split has no usable examples: {summary}")
    return records
