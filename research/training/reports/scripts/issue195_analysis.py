"""Fit prespecified cheap readouts and evaluate all Issue 195 panels."""
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.preprocessing import StandardScaler

from issue193_corpus_prepare import distance, load_features
from issue195_bank import LABELS, RAMPS

ARMS = ("cues", "mel", "lfonet", "clap", "metadata", "mel_average", "mel_shuffle", "shuffled_labels")
ALPHAS = (.1, 1., 10.)


def vector(row, item, arm, label):
    if arm == "metadata":
        return np.asarray([row[k] for k in ("rate", "phase", "strength")])
    field = "mel" if arm in ("mel_average", "mel_shuffle", "shuffled_labels") else arm
    x = item[field]
    if arm == "mel_average":
        return x.mean(0)
    if arm == "mel_shuffle":
        rng = np.random.default_rng(int(row["id"][:8], 16) + LABELS.index(label))
        x = rng.permutation(x, axis=0)
    return x.flatten()


def matrix(rows, arm, labels=LABELS, panel="core"):
    out = [[vector(row, row[panel][label], arm, label) for label in labels] for row in rows]
    array = np.asarray(out, dtype=np.float32)
    return array.reshape(len(rows) * len(labels), -1)


class Fit:
    def __init__(self, x, y, alpha, regression=False):
        self.scale = StandardScaler().fit(x)
        self.width = np.sqrt(x.shape[1])
        self.model = (Ridge(alpha) if regression else RidgeClassifier(alpha)).fit(self.transform(x), y)

    def transform(self, x):
        return self.scale.transform(x) / self.width

    def scores(self, x):
        return self.model.decision_function(self.transform(x))

    def predict(self, x):
        return self.model.predict(self.transform(x))


def quartet_metrics(predicted, rng):
    predicted = np.asarray(predicted).reshape(-1, 4)
    if not len(predicted):
        return None
    confusion = np.asarray([np.bincount(predicted[:, i], minlength=4) for i in range(4)])
    correct = predicted == np.arange(4)
    draws = rng.integers(len(predicted), size=(4000, len(predicted)))
    return {"families": len(predicted), "accuracy": float(correct.mean()),
            "recall": correct.mean(0).tolist(), "confusion": confusion.tolist(),
            "interval": np.quantile(correct.mean(1)[draws].mean(1), [.025, .975]).tolist()}


def align(bank, groups, panels):
    for rows in groups.values():
        for row in rows:
            for panel in panels:
                path = bank / f"{row['id']}-{panel}.pt"
                row[panel] = load_features(path) if path.exists() else {}


def run_analysis(root, manifest):
    rng = np.random.default_rng(195)
    source_groups = manifest["groups"]
    align(root / "bank", source_groups, ("core", "repeat", "shape", "midi", "pair"))
    groups = {fold: [r for r in rows if set(r["core"]) == set(LABELS)] for fold, rows in source_groups.items()}
    train, dev, test = (groups[fold] for fold in ("train", "dev", "test"))
    if min(len(train), len(dev), len(test)) < 8:
        raise ValueError(f"Too few complete quartets: {[len(v) for v in groups.values()]}")
    repeat = [distance(r["core"]["off"]["spectrum"], r["repeat"]["off"]["spectrum"])
              for r in train if "off" in r["repeat"]]
    floor = max(1e-5, 4 * float(np.quantile(repeat, .95))) if repeat else 1e-5
    audibility = []
    for r in test:
        off = r["core"]["off"]["spectrum"]
        threshold = max(floor, .01 * float(np.mean([s.mean() for s in off])))
        changes = [distance(off, r["core"][label]["spectrum"]) for label in LABELS[1:]]
        audibility.append([x > threshold for x in changes])
    audible = np.asarray(audibility)
    classifiers, accuracy = {}, {}
    y_train, y_dev = np.tile(np.arange(4), len(train)), np.tile(np.arange(4), len(dev))
    for arm in ARMS:
        x = matrix(train, arm)
        xv = matrix(dev, arm)
        labels = y_train if arm != "shuffled_labels" else np.concatenate([rng.permutation(4) for _ in train])
        options = [(alpha, Fit(x, labels, alpha)) for alpha in ALPHAS]
        alpha, model = max(options, key=lambda option: np.mean(option[1].predict(xv) == y_dev))
        classifiers[arm] = (alpha, model)
        accuracy[arm] = {"alpha": alpha, "development": float(np.mean(model.predict(xv) == y_dev))}
    lead = max(("cues", "mel", "lfonet", "clap"), key=lambda arm: accuracy[arm]["development"])
    test_predictions = {}
    for arm, (_, model) in classifiers.items():
        xt = matrix(test, arm)
        predicted = model.predict(xt).reshape(-1, 4)
        test_predictions[arm] = predicted
        accuracy[arm].update(test=quartet_metrics(predicted, rng),
                             all_routes_audible=quartet_metrics(predicted[audible.all(1)], rng),
                             one_or_more_quiet=quartet_metrics(predicted[~audible.all(1)], rng),
                             change_stratified_recall={
                                 label: {key: float(np.mean(predicted[mask, index] == index)) if np.any(mask) else None
                                         for key, mask in (("audible", audible[:, index - 1]), ("quiet", ~audible[:, index - 1]))}
                                 for index, label in enumerate(LABELS[1:], 1)})
    # Cluster every paired contrast by family, including all four conditions together.
    draws = rng.integers(len(test), size=(4000, len(test)))
    contrasts = {}
    for left, right in (("mel", "mel_average"), ("mel", "mel_shuffle"), ("cues", "lfonet"), ("cues", "clap")):
        gains = ((test_predictions[left] == np.arange(4)).mean(1) -
                 (test_predictions[right] == np.arange(4)).mean(1))
        contrasts[f"{left}_minus_{right}"] = {"gain": float(gains.mean()),
                                              "interval": np.quantile(gains[draws].mean(1), [.025, .975]).tolist()}
    alpha, winner = classifiers[lead]
    ladder = []
    sizes = sorted({max(8, len(train) * k // 8) for k in (1, 2, 4, 8)})
    for sample in range(4):
        order = rng.permutation(len(train))
        for n in sizes:
            small = [train[i] for i in order[:n]]
            pred = Fit(matrix(small, lead), np.tile(np.arange(4), n), alpha).predict(matrix(dev, lead))
            ladder.append({"families": n, "draw": sample, "accuracy": float(np.mean(pred == y_dev))})
    swaps = [r for r in test if all(label in r["shape"] for label in LABELS[1:])]
    shape_transfer = {}
    if swaps:
        for panel in ("core", "shape"):
            pred = winner.predict(matrix(swaps, lead, LABELS[1:], panel)).reshape(-1, 3)
            shape_transfer[panel] = {"families": len(swaps), "recall": (pred == np.arange(1, 4)).mean(0).tolist()}
    both = [r for r in test if set(r["midi"]) == set(LABELS)]
    performances = {}
    if both:
        a, b = (winner.scores(matrix(both, lead, panel=p)) for p in ("core", "midi"))
        for name, scores in (("A", a), ("B", b), ("A+B", a + b)):
            performances[name] = quartet_metrics(scores.argmax(1), rng)
    shape_fit = shape_recovery(train, test, lead, alpha, root)
    pairs = pair_transfer(train, test, lead, alpha)
    return {"eligible": manifest["counts"], "requested": {k: len(v) for k, v in source_groups.items()},
            "complete": {k: len(v) for k, v in groups.items()}, "lead": lead,
            "chance": .25, "accuracy": accuracy, "contrasts": contrasts, "learning_curve": ladder,
            "audibility": {"floor": floor, "repeat_controls": len(repeat), "per_route": audible.sum(0).tolist()},
            "shape_transfer": shape_transfer, "performances": performances, "shape_recovery": shape_fit, "pairs": pairs,
            "test_rows": [{"id": row["id"], "audible": flags.tolist(),
                           "predictions": {arm: pred[i].tolist() for arm, pred in test_predictions.items()}}
                          for i, (row, flags) in enumerate(zip(test, audible, strict=True))]}


def shape_recovery(train, test, arm, alpha, root):
    x = matrix(train, arm, ("cutoff",))
    y = np.asarray([r["anchor"] for r in train])
    panel = [r for r in test if "cutoff" in r["shape"]]
    out = {"families": len(panel)}
    if panel:
        xt = matrix(panel, arm, ("cutoff",), "shape")
        yt = np.asarray([r["swap"] for r in panel])
        positions = np.linspace(0, 96, 8).round().astype(int)
        coarse = Fit(x, y[:, positions], alpha, regression=True).predict(xt)
        full = np.clip(Fit(x, y, alpha, regression=True).predict(xt), 0, 1)
        estimates = {"mean": y.mean(0), "eight": np.clip([np.interp(np.arange(97), positions, v) for v in coarse], 0, 1),
                     "grid": full}
        out["mse"] = {key: float(np.mean((yt - pred)**2)) for key, pred in estimates.items()}
        np.savez_compressed(root / "shape-predictions.npz", ids=[r["id"] for r in panel], **estimates)
    known = ("cutoff", *RAMPS)
    training = [r for r in train if all(label in r["shape"] for label in known)]
    testing = [r for r in test if all(label in r["shape"] for label in known)]
    if training and testing:
        model = Fit(matrix(training, arm, known, "shape"), np.tile(np.arange(3), len(training)), alpha)
        pred = model.predict(matrix(testing, arm, known, "shape")).reshape(-1, 3)
        out["shape_classification"] = {"families": len(testing), "accuracy": float((pred == np.arange(3)).mean()),
                                       "ramp_direction": float((pred[:, 1:] == np.arange(1, 3)).mean()),
                                       "recall": (pred == np.arange(3)).mean(0).tolist()}
    return out


def pair_transfer(train, test, arm, alpha):
    x = matrix(train, arm)
    y = np.tile(np.arange(4), len(train))
    detectors = [Fit(x, y == index, alpha) for index in range(1, 4)]
    decisions, targets, effect = [], [], []
    for row in test:
        for pair, clip in row["pair"].items():
            labels = pair.split("+")
            values = vector(row, clip, arm, labels[0])[None]
            decisions.append([bool(m.predict(values)[0]) for m in detectors])
            targets.append([label in labels for label in LABELS[1:]])
            effect.append({label: distance(clip["spectrum"], row["core"][other]["spectrum"])
                           for label, other in (labels, labels[::-1])})
    if not decisions:
        return {"renders": 0}
    pred, true = np.asarray(decisions), np.asarray(targets)
    hits = (pred & true).sum(0)
    return {"renders": len(pred), "exact": float((pred == true).all(1).mean()),
            "precision": [float(h / n) if n else None for h, n in zip(hits, pred.sum(0))],
            "recall": [float(h / n) if n else None for h, n in zip(hits, true.sum(0))],
            "added_edge_distances": effect}
