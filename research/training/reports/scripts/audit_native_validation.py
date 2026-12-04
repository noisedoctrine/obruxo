"""Replay the native training trajectory and compare with an audio-independent baseline."""
import argparse
import json
from pathlib import Path
import sys

import torch
from matplotlib.figure import Figure

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("bank", type=Path)
args = parser.parse_args()
out = args.run
research = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(research / name) for name in ("training", "data_generation", "training/reports/scripts")]
from issue193_lfo_heads import BATCH, NATIVE, make_runs
from obruxo_training.lfo_bank import LfoBank

torch.set_num_threads(6)
def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")

records = {"train": [], "dev": []}
for row in load(out / "native-plan.pt")["rows"]:
    fold = row["fold"]
    if fold in records and row["native"] == "controlled":
        records[fold].extend(load(out / "native-cache" / f"{row['id']}-controlled.pt")["data"])

def arrays(fold):
    return tuple(torch.stack([row[key] for row in records[fold]]) for key in ("features", "target"))

x, y = arrays("train")
vx, vy = arrays("dev")
bank = LfoBank(json.loads(args.bank.read_text()))
historical = json.loads((out / "native-curves.json").read_text())["trace"]
saved = load(out / "native-heads.pt")["models"]
mean = y.mean(0)
baseline = ((vy - mean)**2).mean().item()
audit = {"train_mean_dev_mse": baseline, "heads": {}}
fig = Figure(figsize=(11, 5), layout="constrained")
panels = dict(zip(NATIVE, fig.subplots(1, 2, sharey=True)))
for (kind, seed), run in make_runs(NATIVE, bank, x.shape[-1]).items():
    key = f"{kind}:{seed}"
    original = {r["update"]: r for r in historical[key]}
    end = max(original)
    rows = []
    for step in range(end + 1):
        if step in (0, 5, 10, 20, 40) or step in original:
            with torch.no_grad():
                train = (run.model(x, hard=True) - y).square().mean().item()
                dev = (run.model(vx, hard=True) - vy).square().mean().item()
            rows.append({"step": step, "train": train, "dev": dev})
        if step == end:
            break
        ids = run.batch_rng.sample(range(len(x)), BATCH)
        run.optimizer.zero_grad(set_to_none=True)
        (run.model(x[ids]) - y[ids]).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(run.model.parameters(), 1.)
        run.optimizer.step()
    run.model.load_state_dict(saved[key])
    with torch.no_grad():
        saved_train = (run.model(x, hard=True) - y).square().mean().item()
        saved_dev = (run.model(vx, hard=True) - vy).square().mean().item()
    max_delta = max(abs(r["dev"] - original[r["step"]]["dev"]) for r in rows if r["step"] in original)
    audit["heads"][key] = {"replay": rows, "max_replay_delta": max_delta, "saved_train": saved_train, "saved_dev": saved_dev}
    ax = panels[kind]
    color = "C0" if seed == 193 else "C1"
    for metric, style in (("train", "--"), ("dev", "-")):
        ax.plot([r["step"] for r in rows], [r[metric] for r in rows], style, marker=".", color=color, label=f"{metric}, seed {seed}")
for kind, ax in panels.items():
    ax.axhline(baseline, color="black", linestyle=":", label="Train-mean curve on dev")
    ax.set(title={"grid":"97-point grid", "code":"W8D16 codebook"}[kind], xlabel="Optimizer updates", ylabel="Curve MSE (lower is better)")
    ax.legend(fontsize=8)
fig.savefig(out / "native-validation-audit.png", dpi=150)
(out / "native-validation-audit.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit))
