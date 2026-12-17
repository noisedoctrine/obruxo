"""Reconcile the recorded throughput ratios and exact per-control training scope."""

import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def controls():
    inventory = HERE.parents[2] / "modelling/control_scope/stage_a_controls.jsonl"
    for line in inventory.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        active = r["changeable"]
        objective = "none"
        mask = "not predicted"
        if active:
            objective = "cross entropy" if r["choices"] else "clipped normalized MSE"
            mask = "ignore unlisted values" if r["choices"] else "all examples"
        yield {
            "experiment": "shared_batch_xpu_v1", "family": r["family"], "field": r["control_key"],
            "source": r["data_path"], "predicted": str(active), "outputs": str(r["head_outputs"]),
            "minimum": r["minimum"] if active else None, "maximum": r["maximum"] if active else None,
            "choices": r["choices"] if active else None, "mask": mask, "supervision": objective,
            "update": "AdamW on inverse head" if active else "none",
            "value_source": "source patch label" if active else "source patch unchanged",
        }


def check():
    assert len({p["id"] for p in json.loads((HERE / "panel.json").read_text())}) == 32
    rows = read("measurements.csv")
    assert len(rows) == 168
    assert sum(int(r["clips"]) for r in rows) == 5376
    assert sum(int(r["updates"]) for r in rows) == 18624
    groups = {}
    for i, row in enumerate(rows):
        phase, mode, n = row["phase"], row["mode"], int(row["n"])
        assert int(row["clips"]) == 32 and int(row["updates"]) == 2 * n
        rate = 32 / float(row["seconds"])
        assert math.isclose(rate, float(row["rate"]))
        if not n:
            assert mode == "baseline"
            continue
        before = next(b for b in reversed(rows[:i]) if b["mode"] == "baseline")
        after = next(b for b in rows[i + 1:] if b["mode"] == "baseline")
        for field in ("phase", "rep", "key"):
            assert before[field] == row[field] == after[field]
        ratio = 100 * rate / math.sqrt(float(before["rate"]) * float(after["rate"]))
        assert math.isclose(ratio, float(row["retained"]))
        groups.setdefault((phase, mode, n), []).append((row["key"], ratio))
    for summary in read("benchmark.csv"):
        if summary["mode"] == "baseline":
            continue
        runs = groups.pop((summary["phase"], summary["mode"], int(summary["n"])))
        assert sorted(int(k) for k, _ in runs) == [36, 48, 60, 72]
        values = [v for _, v in runs]
        assert math.isclose(statistics.geometric_mean(values), float(summary["retained"]))
        assert sum(v >= 95 for v in values) == int(summary["passes"])
    assert not groups
    scope = list(controls())
    assert len(scope) == 979 and sum(int(c["outputs"]) for c in scope) == 14
    assert sum(c["predicted"] == "True" for c in scope) == 11
    assert read("controls.csv") == [{k: "" if v is None else str(v) for k, v in r.items()} for r in scope]


if __name__ == "__main__":
    import sys

    if "--write-controls" in sys.argv:
        with (HERE / "controls.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=next(controls()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(controls())
    check()
    print("Verified 168 trials, 31 training configurations and 979 control records.")
