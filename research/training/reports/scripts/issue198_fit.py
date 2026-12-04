"""Matched set predictors for one pass routing, with round robin training."""
from ctypes import byref, c_ulonglong
from itertools import permutations, product
from time import monotonic
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from obruxo_training.audit import write_json
from obruxo_training.trainer import atomic_torch_save
from issue198_data import CAP, COMPONENTS, CONTROLS, DEST, LIMIT, PAIRS, SOURCES
from issue198_prepare import check_stop

DEPTHS = np.asarray([LIMIT[j] for _, j in PAIRS])
THRESHOLDS = (.20, .30, .40, .50, .60, .70)


def active_clock():
    if sys.platform != "win32":
        return monotonic()
    from ctypes import windll
    stamp = c_ulonglong()
    if not windll.kernel32.QueryUnbiasedInterruptTime(byref(stamp)):
        raise OSError("Cannot read Windows awake clock")
    return stamp.value / 1e7


def canonical_source(graph, groups):
    """Make synonymous source ids consistent without changing their edge bundles."""
    remap = {}
    for group in groups:
        keys = {s: tuple(sorted(d for origin, d, _ in graph if origin == s)) for s in group}
        ordered = sorted(group, key=lambda s: (not keys[s], keys[s], s))
        remap.update(zip(ordered, sorted(group), strict=True))
    return sorted((remap.get(s, s), d, value) for s, d, value in graph)


def oscillator_permutations(graph, groups):
    for swaps in product(*(permutations(group) for group in groups)):
        mapping = {i: j for group, perm in zip(groups, swaps, strict=True) for i, j in zip(group, perm, strict=True)}
        yield [(s, PAIRS.index((mapping.get(PAIRS[d][0], PAIRS[d][0]), PAIRS[d][1])), amount)
               for s, d, amount in graph]


class RouteHead(nn.Module):
    def __init__(self, shape, factored):
        super().__init__()
        steps, width = shape
        hidden = 96
        self.audio = nn.Sequential(nn.LayerNorm(width - 12), nn.Linear(width - 12, hidden))
        self.stereo = nn.Linear(12, hidden)
        self.pos = nn.Parameter(torch.randn(steps, hidden) * .02)
        self.encode = nn.TransformerEncoderLayer(hidden, 4, 2 * hidden, dropout=.1,
                                                  batch_first=True, norm_first=True)
        self.inventory = nn.Linear(len(COMPONENTS) + 1, hidden, bias=False)
        self.queries = nn.Parameter(torch.randn(CAP, hidden) * .10)
        self.decode = nn.TransformerDecoderLayer(hidden, 4, 2 * hidden, dropout=.1,
                                                  batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.route = nn.Linear(hidden, 1 + SOURCES + 1)
        self.factored = factored
        self.destination = nn.Linear(hidden, len(DEST) if not factored else len(COMPONENTS) + len(CONTROLS))
        self.register_buffer("component_ids", torch.tensor([i for i, _ in PAIRS]))
        self.register_buffer("control_ids", torch.tensor([j for _, j in PAIRS]))

    def forward(self, x, mask):
        memory = self.encode(self.audio(x[..., :-12]) + self.stereo(x[..., -12:]) + self.pos)
        query = self.queries.unsqueeze(0) + self.inventory(mask).unsqueeze(1)
        y = self.norm(self.decode(query, memory))
        common = self.route(y)
        logits = self.destination(y)
        if self.factored:
            logits = logits[..., self.component_ids] + logits[..., len(COMPONENTS) + self.control_ids]
        # The inventory flag is always zero for the main task and retrieval.
        allowed = (mask[:, :1] == 0) | (mask[:, 1:][:, self.component_ids] > 0)
        logits = logits.masked_fill(~allowed[:, None, :], -1e4)
        return common[..., 0], common[..., 1:-1], logits, common[..., -1].tanh()


def batch_data(rows, indices, device, oracle=None):
    batch = [rows[i] for i in indices]
    features = torch.as_tensor(np.stack([row["features"] for row in batch]), device=device, dtype=torch.float32)
    masks = torch.zeros((len(batch), 1 + len(COMPONENTS)), device=device)
    if oracle is None:
        oracle = np.zeros(len(batch), dtype=bool)
    if np.any(oracle):
        masks[oracle] = torch.tensor([[1, *row["inventory"]] for row, use in zip(batch, oracle, strict=True) if use],
                                     dtype=torch.float32, device=device)
    return batch, features, masks


def set_loss(logits, batch):
    presence, source, dest, depth = logits
    target = torch.zeros_like(presence)
    s_log, d_log = source.log_softmax(-1), dest.log_softmax(-1)
    batch_ids, slot_ids, wanted_s, wanted_d, wanted_v = [], [], [], [], []
    # The assignment sees a detached CPU copy. Gradients are taken on the selected pairs.
    p, s, d, v = (x.detach().float().cpu().numpy() for x in (presence, s_log, d_log, depth))
    for i, row in enumerate(batch):
        graph = row["_target"]
        if not graph:
            continue
        origins, destinations, amount = map(np.asarray, zip(*graph, strict=True))
        amount = amount / DEPTHS[destinations]
        cost = (-p[i, :, None] - s[i][:, origins] - d[i][:, destinations] +
                np.abs(v[i, :, None] - amount))
        slots, labels = linear_sum_assignment(cost)
        batch_ids.extend([i] * len(slots))
        slot_ids.extend(slots)
        wanted_s.extend(origins[labels])
        wanted_d.extend(destinations[labels])
        wanted_v.extend(amount[labels])
    if not slot_ids:
        return F.binary_cross_entropy_with_logits(presence, target)
    matched = batch_ids, slot_ids
    target[matched] = 1
    existence = F.binary_cross_entropy_with_logits(presence, target, reduction="none")
    existence = (existence[target.bool()].mean() + existence[~target.bool()].mean()
                 if not target.bool().all() else existence.mean())
    amounts = torch.as_tensor(wanted_v, dtype=depth.dtype, device=depth.device)
    return (existence - s_log[matched][range(len(slot_ids)), wanted_s].mean()
            - d_log[matched][range(len(slot_ids)), wanted_d].mean()
            + F.smooth_l1_loss(depth[matched], amounts, beta=.25))


def logits_for(model, rows, device, oracle=False):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(rows), 128):
            indices = range(start, min(start + 128, len(rows)))
            _, x, mask = batch_data(rows, indices, device, np.full(len(indices), oracle))
            p, s, d, depth = model(x, mask)
            result.extend(zip(p.sigmoid().cpu().numpy(), s.argmax(-1).cpu().numpy(),
                              d.argmax(-1).cpu().numpy(), depth.cpu().numpy(), strict=True))
    return result


def decode(logits, threshold):
    p, s, d, depth = logits
    result = {}
    for i in np.argsort(-p, kind="stable"):
        if p[i] < threshold:
            break
        key = int(s[i]), int(d[i])
        value = float(depth[i] * DEPTHS[d[i]])
        if abs(value) >= 1e-6:
            result.setdefault(key, value)
    return [(a, b, value) for (a, b), value in sorted(result.items())]


def align_sources(pred, truth, groups):
    """Match whole outgoing bundles with one shared permutation per LFO group."""
    if not groups:
        return pred
    expected = {(s, d) for s, d, _ in truth}
    remap = {}
    for group in groups:
        cost = np.array([[sum((target, d) in expected for origin, d, _ in pred if s == origin)
                          for target in group] for s in group], dtype=float)
        # Prefer the physical label when whole-bundle matches tie.
        cost += np.eye(len(group)) * .001
        left, right = linear_sum_assignment(cost, maximize=True)
        remap.update((group[i], group[j]) for i, j in zip(left, right, strict=True))
    return [(remap.get(s, s), d, v) for s, d, v in pred]


def align_graph(pred, truth, groups):
    if not groups["oscillator"]:
        return align_sources(pred, truth, groups["source"])
    expected = {(s, d) for s, d, _ in truth}
    expected_dest = {d for _, d in expected}
    options = (align_sources(g, truth, groups["source"])
               for g in oscillator_permutations(pred, groups["oscillator"]))
    return max(options, key=lambda g: (sum((s, d) in expected for s, d, _ in g),
                len(expected_dest & {d for _, d, _ in g})))


def oscillator_set(graph):
    return {PAIRS[d][0] for _, d, _ in graph if PAIRS[d][0] < 3}


def selection_score(rows, outputs, threshold):
    totals = {"native": np.zeros(2), "controlled": np.zeros(2)}
    instance = []
    for row, logits in zip(rows, outputs, strict=True):
        truth = row["graph"]
        pred = align_graph(decode(logits, threshold), truth, row["equivalence"])
        t, p = ({(s, d) for s, d, _ in graph} for graph in (truth, pred))
        totals["native" if row["case"] == "native" else "controlled"] += (2 * len(t & p), len(t) + len(p))
        if sum(row["inventory"][:3]) > 1 and oscillator_set(truth):
            instance.append(oscillator_set(truth) == oscillator_set(pred))
    scores = [num / den for num, den in totals.values() if den]
    return .75 * (float(np.mean(scores)) if scores else 0.) + .25 * (float(np.mean(instance)) if instance else 0.)


def fit(args, records, progress):
    train, val = records["train"], records["validation"]
    for row in train:
        groups = row["equivalence"]
        row["_target"] = min(canonical_source(graph, groups["source"])
                             for graph in oscillator_permutations(row["graph"], groups["oscillator"]))
    device = torch.device(args.device)
    output = args.output
    names = ("flat", "factored")
    seeds = (198, 733)
    states, curves = {}, []
    progress.set("Train and validate matched routing heads", len(names) * len(seeds) * args.rounds, 3)
    for seed in seeds:
        for name in names:
            torch.manual_seed(seed)
            model = RouteHead(train[0]["features"].shape, factored=name == "factored").to(device)
            states[name, seed] = {"model": model, "optim": torch.optim.AdamW(model.parameters(), lr=4e-4),
                                  "best": -1., "stale": 0, "seconds": 0., "updates": 0}

    clock = active_clock()
    for index in range(args.rounds):
        for (name, seed), state in states.items():
            check_stop(output)
            if state["stale"] >= args.patience or state["seconds"] >= args.seconds / len(states):
                continue
            if active_clock() - clock >= args.seconds * .98:
                break
            started = active_clock()
            model, optim = state["model"], state["optim"]
            model.train()
            torch.manual_seed(seed + 1009 * index)
            rng = np.random.default_rng(seed + 1009 * index)
            losses = []
            allowance = max(.1, min(args.seconds - (started - clock),
                                    args.seconds / len(states) - state["seconds"]))
            for update in range(args.updates):
                if update % 8 == 0:
                    check_stop(output)
                    if active_clock() - started >= allowance * .91:
                        break
                indices = rng.integers(len(train), size=48)
                # These steps share both kinds of inputs across arms. Main scoring is blind.
                batch, x, mask = batch_data(train, indices, device, rng.random(len(indices)) < .25)
                optim.zero_grad(set_to_none=True)
                loss = set_loss(model(x, mask), batch)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                optim.step()
                losses.append(float(loss.detach().cpu()))
            if not losses:
                continue
            outputs = logits_for(model, val, device)
            value, threshold = max((selection_score(val, outputs, threshold), threshold) for threshold in THRESHOLDS)
            state["seconds"] += active_clock() - started
            state["updates"] += len(losses)
            state["stale"] += 1
            if value > state["best"] + 1e-5:
                state["best"], state["threshold"], state["stale"] = value, threshold, 0
                state["weights"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                atomic_torch_save(output / f"best-{name}-{seed}.pt",
                                  {"model": state["weights"], "threshold": threshold, "round": index + 1,
                                   "validation_score": value})
            curves.append({"arm": name, "seed": seed, "round": index + 1, "updates": state["updates"],
                           "training_loss": float(np.mean(losses)), "validation_score": value,
                           "threshold": threshold, "seconds": state["seconds"]})
            write_json(output / "curves.json", curves)
            progress.update(len(curves), log=True, message=f"{name}/{seed} · validation {value:.3f}")
        if active_clock() - clock >= args.seconds * .98 or all(
                s["stale"] >= args.patience or s["seconds"] >= args.seconds / len(states) for s in states.values()):
            break

    elapsed = active_clock() - clock
    write_json(output / "training-budget.json", {"awake_seconds": elapsed, "cap_seconds": args.seconds,
                                                  "patience_rounds": args.patience, "batch_size": 48})
    trained = {}
    for (name, seed), state in states.items():
        if "weights" not in state:
            raise RuntimeError(f"No validation checkpoint for {name}/{seed}")
        state["model"].load_state_dict(state["weights"])
        trained[name, seed] = state["model"], state["threshold"]
    return trained
