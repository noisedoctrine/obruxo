"""Recompute the reported comparisons from the public, anonymized measurements."""

import csv
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ("A1", "Pitch-L", "Adaptive-R")
SEEDS = (20501, 20502, 20503)
CASES = tuple(f"P{i:02d}" for i in range(1, 33))


def load(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(candidate, reference, draws):
    # Each preset contributes once, regardless of the number of seeds.
    x, y = candidate.mean(axis=1), reference.mean(axis=1)
    delta = y - x
    gain = 100 * (1 - x.mean() / y.mean())
    low, high = np.percentile(100 * (1 - x[draws].mean(1) / y[draws].mean(1)), [2.5, 97.5])
    keep = np.argsort(delta)[:-3]
    trimmed = 100 * (1 - x[keep].mean() / y[keep].mean())
    print(f"  {x.mean():.4f} vs {y.mean():.4f}, {gain:+.1f}% [{low:+.1f}, {high:+.1f}], "
          f"{sum(delta > 0)}/32 wins, without three biggest wins {trimmed:+.1f}%")
    return round(gain, 1), int(sum(delta > 0))


def check_training():
    controls = load("controls")
    assert len({r["field"] for r in controls}) == len(controls) == 912
    assert sum(int(r["learned"]) for r in controls) == 23
    assert sum(int(r["outputs"]) for r in controls) == 52
    screen = load("screen")
    assert len(screen) == 28
    rounds = load("rounds")
    assert {r["model"] for r in rounds} == {r["model"] for r in screen if int(r["trained"])}
    assert {r["model"] for r in screen if int(r["finalist"])} == set(MODELS)
    assert sum(int(r["trained"]) for r in screen) == 16
    assert sum(r["checkpoint"] == "1" for r in screen) == 13
    for row in screen:
        model = row["model"]
        passed = model == "A1" or (int(row["one"]) >= 4 and int(row["ten"]) >= 7)
        assert passed == bool(int(row["trained"]))
        if passed:
            history = [r for r in rounds if r["model"] == model]
            assert all(int(r["updates"]) == i * 48 for i, r in enumerate(history, 1))
            assert min(history, key=lambda r: float(r["anchor_score"]))["round"] == row["checkpoint"]
    native = [r for r in load("native") if r["arm"] == "A2"]
    assert Counter(r["case"] for r in native) == Counter({f"P{i:02d}": 3 for i in range(1, 31)})
    assert Counter(r["bin"] for r in native) == {"quiet": 30, "close": 30, "loud": 30}
    assert all(float(r["predicted_end"]) < float(r["predicted_start"]) for r in native)
    assert sum(float(r["native_end"]) < float(r["native_start"]) for r in native) == 60
    assert sum(float(r["native_end"]) < min(float(r["native_start"]), float(r["native_random"])) for r in native) == 54
    assert sum(float(r["transfer_end"]) < float(r["transfer_start"]) for r in native) == 56


def main():
    check_training()
    draws = np.random.default_rng(20530).integers(32, size=(20_000, 32))
    rows = load("heldout")
    index = {(r["case"], int(r["seed"]), r["model"], r["midi"]): r for r in rows}
    assert len(rows) == len(index) == 576
    assert set(index) == set(product(CASES, SEEDS, MODELS, ("same", "changed")))
    for row in rows:
        row["LU"] = abs(float(row["target_lufs"]) - float(row["output_lufs"]))

    def matrix(model, metric, midi):
        return np.array([[float(index[c, seed, model, midi][metric]) for seed in SEEDS] for c in CASES])

    for midi, model in product(("changed", "same"), MODELS[1:]):
        print(f"{midi} / {model} vs A1")
        for metric in ("Mel", "matched Mel", "LU", "matched CLAP", "Pitch class", "Modulation", "Width"):
            print(metric, end=" ")
            result = summarize(matrix(model, metric, midi), matrix("A1", metric, midi), draws)
            if midi == "changed" and model == "Pitch-L" and metric == "Mel":
                assert result == (26.4, 22)

    swaps = load("swap")
    pairs = {(r["case"], int(r["seed"]), r["case"] == r["donor"]): r for r in swaps}
    assert len(swaps) == len(pairs) == 192
    for seed in SEEDS:
        assert {pairs[c, seed, False]["donor"] for c in CASES} == set(CASES)
    for metric in ("raw", "matched", "level_error"):
        print("Swap", metric, end=" ")
        true, shuffled = [np.array([[float(pairs[c, seed, correct][metric]) for seed in SEEDS]
                                    for c in CASES]) for correct in (True, False)]
        result = summarize(true, shuffled, draws)
        if metric == "raw":
            assert result == (39.0, 31)


if __name__ == "__main__":
    main()
