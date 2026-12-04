"""Shared readouts for editable modulation representations."""
from dataclasses import dataclass
from random import Random
import sys
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from obruxo_training.lfo_bank import INDEX_SIZES, LfoCode
from obruxo_training.lfo_loss import _shift

SEEDS = (193, 733)
PAPER = ("time", "grid", "code")
NATIVE = ("grid", "code")
WIDTHS = {"time": 1501, "grid": 97, "code": 193}
SIDE_WIDTH = 8
LR = .001
BATCH = 16


if sys.platform == "win32":
    from ctypes import POINTER, WinDLL, WinError, byref, c_uint64
    from ctypes.wintypes import BOOL

    _awake_clock = WinDLL("kernel32", use_last_error=True).QueryUnbiasedInterruptTime
    _awake_clock.argtypes = [POINTER(c_uint64)]
    _awake_clock.restype = BOOL

    def training_clock():
        """Measure elapsed time while Windows is awake."""
        ticks = c_uint64()
        if not _awake_clock(byref(ticks)):
            raise WinError()
        return ticks.value / 10_000_000
else:
    training_clock = monotonic


class ShapeHeads(nn.Module):
    def __init__(self, label, bank, features):
        super().__init__()
        self.label = label
        self.linear = nn.Sequential(nn.LayerNorm(features), nn.Linear(features, 160), nn.GELU(),
                                    nn.Linear(160, WIDTHS[label]))
        self.register_buffer("base", torch.as_tensor(bank.assets.base_dictionary))
        self.register_buffer("residual", torch.as_tensor(np.stack(bank.assets.residual_layer_dictionaries)))

    def decode(self, output, *, hard):
        if self.label != "code":
            return output.sigmoid()
        options = output[:, :160].split(INDEX_SIZES, dim=-1)
        phase = output[:, 160:177].sigmoid().clamp(max=1 - 1e-7)
        gain = 2 * output[:, 177:].tanh()
        dictionaries = (self.base, *self.residual.unbind())
        atoms = []
        for logits, dictionary in zip(options, dictionaries, strict=True):
            if hard:
                atoms.append(dictionary[logits.argmax(-1)])
            else:
                weights = logits.softmax(-1)
                choice = F.one_hot(weights.argmax(-1), logits.shape[-1]).to(weights)
                # Hard choice in the forward path, soft mixture in the backward path.
                atoms.append((choice + weights - weights.detach()) @ dictionary)
        shifted = _shift(torch.stack(atoms, dim=1), phase)
        return (shifted[:, 0] + (shifted[:, 1:] * gain[..., None]).sum(1)).clamp(0, 1)

    def forward(self, features, *, hard=False):
        return self.decode(self.linear(features.float()), hard=hard)

    def native_curves(self, features, bank):
        output = self.linear(features.float())
        if self.label != "code":
            return output.sigmoid().detach().cpu().numpy()
        indices = torch.stack([logits.argmax(-1) for logits in output[:, :160].split(INDEX_SIZES, dim=-1)], dim=1)
        phases = output[:, 160:177].sigmoid().clamp(max=1 - 1e-7).detach().cpu().numpy()
        gains = (2 * output[:, 177:].tanh()).detach().cpu().numpy()
        codes = [LfoCode(tuple(idxs.tolist()), tuple(p.tolist()), tuple(g.tolist()))
                 for idxs, p, g in zip(indices.cpu(), phases, gains, strict=True)]
        return bank.decode(codes)


def grid97(target):
    return F.interpolate(target[:, None], size=97, mode="linear", align_corners=True)[:, 0]


def time1501(curve):
    if curve.shape[-1] == 1501:
        return curve
    return F.interpolate(curve[:, None], size=1501, mode="linear", align_corners=True)[:, 0]


def descriptor(latent):
    data = F.adaptive_avg_pool1d(latent.transpose(1, 2), 32)
    return data.flatten(1)


@dataclass
class HeadRun:
    kind: str
    seed: int
    model: ShapeHeads
    optimizer: torch.optim.Optimizer
    batch_rng: Random
    trace: list
    best_state: dict | None = None
    best_loss: float = float("inf")
    stale: int = 0
    updates: int = 0
    seconds: float = 0


def make_runs(arms, bank, features):
    states = {}
    for seed in SEEDS:
        for kind in arms:
            torch.manual_seed(seed)
            model = ShapeHeads(kind, bank, features)
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
            states[kind, seed] = HeadRun(kind, seed, model, optimizer, Random(seed), [])
    return states


def round_robin(data, states, train_loss, evaluate, progress, args, *, phase, stage, block_updates, deadline):
    """Train in contiguous blocks and give every live head the same updates each round."""
    steps = min(args.rounds, max(1, int(args.updates / block_updates)))
    progress.set(phase, steps * len(states), stage)
    batches = list(states)
    round_record = []
    stopped = 0
    for step in range(steps):
        live = [key for key in batches if states[key].stale < args.patience]
        if not live or training_clock() >= deadline:
            break
        order = live[step % len(live):] + live[:step % len(live)]
        began = training_clock()
        for key in order:
            run = states[key]
            started = training_clock()
            run.model.train()
            for _ in range(block_updates):
                if training_clock() >= deadline or (args.output / "stop.request").exists():
                    break
                ids = run.batch_rng.sample(range(len(data["features"])), min(BATCH, len(data["features"])))
                run.optimizer.zero_grad(set_to_none=True)
                loss = train_loss(run.model, data, ids)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"{run.kind} seed {run.seed} produced non-finite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(run.model.parameters(), 1.)
                run.optimizer.step()
                run.updates += 1
            run.seconds += training_clock() - started
            if (args.output / "stop.request").exists():
                raise InterruptedError("Worker stop requested")
            run.model.eval()
            value = evaluate(run.model, deadline)
            if value is None:
                break
            best = value < run.best_loss - 1e-6
            if best:
                run.best_state = {name: val.detach().clone() for name, val in run.model.state_dict().items()}
                run.best_loss, run.stale = value, 0
            elif step >= 2:
                run.stale += 1
            run.trace.append(dict(round=step + 1, update=run.updates, dev=value, best=best, seconds=run.seconds))
            stopped += 1
            progress.update(stopped, log=True, message=f"{run.kind} {run.seed} · update {run.updates} · dev {value:.6g}")
        round_record.append(training_clock() - began)
    for run in states.values():
        if run.best_state is None:
            raise RuntimeError(f"No development checkpoint for {run.kind} seed {run.seed}")
        run.model.load_state_dict(run.best_state)
        run.model.eval()
    return {f"{r.kind}:{r.seed}": r.trace for r in states.values()}, round_record
