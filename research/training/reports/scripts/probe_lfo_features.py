"""Cheap development-only tests of signal in frozen native LFO descriptors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def read_rows(root, fold):
    rows = []
    for row in load(root / "native-plan.pt")["rows"]:
        if row["native"] == "controlled" and row["fold"] == fold:
            cache = load(root / "native-cache" / f"{row['id']}-controlled.pt")["data"]
            if cache:
                rows.append(cache[0])
    assert len({r["family"] for r in rows}) == len(rows)
    return rows


def designs(features):
    audio = features[:, :-8].reshape(len(features), 64, 32)
    return {"context": features[:, -8:], "time_average": audio.mean(2),
            "temporal_audio": features[:, :-8], "audio_and_context": features}


def predictions(train, query, target):
    mean = target.mean(0)
    yield "mean", np.broadcast_to(mean, (len(query), len(mean)))
    for name, matrix in designs(train).items():
        x = matrix - matrix.mean(0)
        v = designs(query)[name] - matrix.mean(0)
        scale = np.maximum(matrix.std(0), 1e-5) * np.sqrt(matrix.shape[1])
        x, v = x / scale, v / scale
        kernel, cross = x @ x.T, v @ x.T
        eig, basis = np.linalg.eigh(kernel)
        for strength in (.1, 1., 10.):
            weights = (cross @ basis) / (np.maximum(eig, 0) + strength)
            yield f"{name}_ridge_{strength:g}", np.clip(mean + weights @ (basis.T @ (target - mean)), 0, 1)
        dist = np.diag(kernel)[None, :] - 2 * cross
        yield name + "_3nn", target[np.argsort(dist, axis=1)[:, :3]].mean(1)
        if name == "temporal_audio":
            shuffled = np.random.default_rng(193).permutation(target)
            weights = (cross @ basis) / (np.maximum(eig, 0) + 1.)
            yield "shuffled_temporal_ridge_1", np.clip(mean + weights @ (basis.T @ (shuffled - mean)), 0, 1)


def run(root, output):
    train, dev = (read_rows(root, fold) for fold in ("train", "dev"))
    assert not ({r["family"] for r in train} & {r["family"] for r in dev})
    rows = train + dev
    x, y = (np.stack([r[key].numpy() for r in rows]).astype(float) for key in ("features", "target"))
    ids = np.arange(len(train))
    folds = np.array_split(np.random.default_rng(193).permutation(ids), 5)
    scores = {"train_oof": {}, "dev": {}}
    for query in [*folds, np.arange(len(train), len(rows))]:
        fit = np.setdiff1d(ids, query)
        split = "train_oof" if query[0] < len(train) else "dev"
        for name, pred in predictions(x[fit], x[query], y[fit]):
            scores[split].setdefault(name, []).extend(((pred - y[query])**2).mean(1).tolist())
    summary = {}
    for split, metrics in scores.items():
        mean = np.array(metrics["mean"])
        samples = np.random.default_rng(193).integers(len(mean), size=(4000, len(mean)))
        summary[split] = {}
        for name, values in metrics.items():
            delta = mean - values
            summary[split][name] = {"mse": float(np.mean(values)), "gain": float(delta.mean()),
                                    "paired_interval": np.quantile(delta[samples].mean(1), [.025, .975]).tolist()}
    output.write_text(json.dumps({"counts": [len(train), len(dev)], "scores": summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.run, args.output)
