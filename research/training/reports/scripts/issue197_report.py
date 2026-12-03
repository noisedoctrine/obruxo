"""Summarize held-out recovery using matched cases and publish the case denominators."""
from collections import Counter
import gzip
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from obruxo_training.audit import write_json

KNOWN = ["off", "mean_supplied", "temporal", "grid_revised", "spline_revised", "code_revised"]
JOINT = ["off", "mean_blind", "mean_supplied", *(name + "_" + stage for name in ("retrieve", "flow")
                                                for stage in ("first", "ranked", "revised", "oracle"))]


def summarize(rows, methods, baseline):
    matched = [r for r in rows if all(r.get(m, {}).get("error") is not None for m in methods)]
    info = {"attempted": len(rows), "matched": len(matched),
            "valid": {m: sum(r.get(m, {}).get("error") is not None for r in rows) for m in methods}}
    reference = [r for r in rows if all(r.get(m, {}).get("error") is not None for m in ("off", baseline))]
    info["reference_valid"] = len(reference)
    info["method_specific"] = {}
    for name in methods:
        usable = [r for r in reference if r.get(name, {}).get("error") is not None]
        denom = sum(r["off"]["error"] for r in usable)
        total = sum(r["off"]["error"] for r in reference)
        penalty = sum(r[name]["error"] if r.get(name, {}).get("error") is not None else
                      max(.003, 2*r["off"]["error"]) for r in reference)
        info["method_specific"][name] = {"families": len(usable),
                "recovery": 1-sum(r[name]["error"] for r in usable)/denom if denom else None,
                "failure_penalized_recovery": 1-penalty/total if total else None}
    if not matched:
        return info
    off, mean = [np.array([r[m]["error"] for r in matched]) for m in ("off", baseline)]
    draws = np.random.default_rng(197).integers(len(matched), size=(4000, len(matched)))
    scale = off[draws].sum(1)
    metrics = {}
    for name in methods:
        err = np.array([r[name]["error"] for r in matched])
        gains = (off - err)[draws].sum(1)
        metrics[name] = {"recovery": float(1 - err.sum()/off.sum()) if off.sum() else None,
                         "interval": np.quantile(gains[scale > 0] / scale[scale > 0], [.025, .975]).tolist() if (scale > 0).any() else None,
                         "gain_over_mean": float((mean-err).sum()/off.sum()) if off.sum() else None,
                         "mae": float(np.mean([r[name]["mae"] for r in matched])) if name != "off" else None,
                         "route_accuracy": float(np.mean([r[name]["route"] for r in matched]))}
    info["arms"] = metrics
    return info


def fmt(x, percent=True):
    if x is None:
        return "—"
    return f"{100*x:.1f}%" if percent else f"{x:.3f}"


def inventory(out):
    registry = Path(__file__).resolve().parents[3] / "modelling/control_scope/stage_a_controls.jsonl"
    fields = [json.loads(line) for line in registry.read_text(encoding="utf-8").splitlines()]
    controls, doc = [], ["# Prediction scope", ""]
    arms = {"temporal": 97, "grid": 97, "spline": 8, "code": 193, "retrieve": 0, "flow": 21}
    for arm, width in arms.items():
        joint = arm in ("retrieve", "flow")
        counts = {}
        for f in fields:
            key, family = f["control_key"], f["family"]
            shape = family == "lfo.curve"
            # The experiments infer the normalized route depth and oscillator/filter destination.
            routed = family in ("modulation.destination", "modulation.amount") or family == "lfo.frequency"
            predicted = shape or (joint and routed)
            name = family if shape or routed else family.split(".")[0]
            n, total = counts.get(name, (0, 0))
            counts[name] = (n + int(predicted), total + 1)
            controls.append({"arm": arm, "key": key, "path": f["data_path"], "family": family,
                             "status": "eligible" if predicted else "fixed", "mask": "one assigned route or LFO per case" if predicted else None,
                             "fixed_source": None if predicted else "case background and supplied controls",
                             "model_outputs_shared_per_case": width, "range": [f["minimum"], f["maximum"]],
                             "method": arm if predicted else "fixed", "signal": "see protocol" if predicted else "none"})
        doc.extend([f"## {arm}", "", "| Family | Eligible / inventory |", "|---|---:|"])
        doc.extend(f"| {name} {'✅' if n else '❌'} | {n}/{total} |" for name,(n,total) in sorted(counts.items()))
        doc.extend(["", "Only the selected source slot and experimental route are eligible per case.", ""])
    (out/"controls.jsonl.gz").write_bytes(gzip.compress("\n".join(map(json.dumps,controls)).encode(),mtime=0))
    (out/"CONTROL_SCOPE.md").write_text("\n".join(doc),encoding="utf-8")


def export(out):
    cases = [json.loads(p.read_text()) for p in sorted((out/"cases").glob("*.json"))]
    receipts = Counter(json.loads(line)["status"] for line in (out/"renders.jsonl").open(encoding="utf-8"))
    summary = {"render_receipts": dict(receipts), "panels": {}, "temporal": {}}
    text = ["# Editable LFO recovery", "", "Scores measure how much changed-MIDI mel error a prediction removes "
            "relative to disabling the experimental route. Zero matches the muted control. One hundred percent "
            "reproduces the reference sound. Gains over the training mean use the same denominator.", ""]
    for task, arms, baseline in (("known",KNOWN,"mean_supplied"), ("joint",JOINT,"mean_blind")):
        text.extend([f"## {task.capitalize()} routing and playback controls", "",
                     "| Arm | Simple patch recovery | Corpus recovery | Corpus gain over mean (pp) | Corpus shape MAE |",
                     "|---|---:|---:|---:|---:|"])
        values = {}
        for domain in ("simple","corpus"):
            records = [r["outputs"][task] for r in cases if r["domain"] == domain]
            values[domain] = summarize(records, arms, baseline)
        summary["panels"][task] = values
        for arm in arms:
            a, b = (values[d].get("arms",{}).get(arm,{}) for d in ("simple","corpus"))
            gain = b.get("gain_over_mean")
            gain_text = "—" if gain is None else f"{100*gain:+.1f}"
            text.append(f"| {arm} | {fmt(a.get('recovery'))} | {fmt(b.get('recovery'))} | "
                        f"{gain_text} | {fmt(b.get('mae'),False)} |")
        text.extend(["", "Matched valid cases: " + ", ".join(f"{domain} {v['matched']}/{v['attempted']}" for domain,v in values.items()) + ".", ""])
    for domain in ("simple","corpus"):
        vals = [r["clock_prediction"] for r in cases if r["domain"]==domain and r["clock_prediction"]]
        summary["temporal"][domain] = {k: float(np.mean(nums)) for k in ("trace_mae","mean_trace_mae","trace_correlation")
                                       if (nums := [v[k] for v in vals if v[k] is not None])}
    text.extend(["The temporal readout trains on the simple host. Flow and retrieval use domain-specific training audio. "
                 "The known panel supplies the cutoff destination, phase, rate and depth. The joint panel supplies the host, "
                 "source slot and starting phase. Corpus and simple targets share donor shapes and MIDI. Each panel has its own "
                 "complete-case denominator. The simple domain has one host. The test donors come from the previous held-out fold. "
                 "Per-case files include failed renders and candidate losses, allowing checks for selection bias.", "",
                 "First is the unranked proposal. Ranked and revised use only input MIDI. Oracle picks among the "
                 "initial proposals using the evaluation performance and is an upper-bound diagnostic. "
                 "Mean supplied uses the correct controls. Mean blind uses fixed cutoff, rate and depth.", "",
                 "[Metrics and valid counts](summary.json) · [Scope](CONTROL_SCOPE.md) · [Control inventory](controls.jsonl.gz)", "",
                 "![Flow validation](validation.png)"])
    write_json(out/"summary.json",summary)
    inventory(out)
    fig=Figure(figsize=(6,3), layout="constrained")
    ax=fig.subplots()
    for name, fit in json.loads((out/"fits.json").read_text()).items():
        ax.plot([r["step"] for r in fit["flow_curve"]],[r["validation_loss"] for r in fit["flow_curve"]],label=name)
    ax.set(xlabel="Optimizer updates", ylabel="Validation flow MSE")
    ax.legend()
    fig.savefig(out/"validation.png",dpi=150)
    (out/"REPORT.md").write_text("\n".join(text),encoding="utf-8")
