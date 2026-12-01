"""Round-robin training for the broad corpus routing benchmark."""
from dataclasses import dataclass, field
import math
from random import Random
from time import monotonic

import numpy as np
import torch

from obruxo_training.audit import write_json
from obruxo_training.trainer import atomic_torch_save
from issue193_wide_eval import NativePanel, calibrate, selection
from issue193_wide_models import ARMS, SEEDS, RouteModel, editor_loss, graphs, inputs, one_pass, one_pass_loss

BATCH = 16
RATE = .0004
PATIENCE = 3
WARMUP = 2
DELTA = 1e-6


@dataclass
class State:
    model: RouteModel
    optimizer: torch.optim.Optimizer
    rng: torch.Generator
    updates: int = 0
    seconds: float = 0.
    best: float = math.inf
    stale: int = 0
    threshold: float = .5
    trace: list = field(default_factory=list)


def balanced_dev(rows):
    audible = [row for row in rows if row["panels"][0]["audible"]]
    clean = [row for row in rows if not row["graph"]]
    rng = Random(193)
    panels = []
    for group, size in ((audible, 20), (clean, 8)):
        rng.shuffle(group)
        # Give each independent family a chance before filling from duplicate groups.
        first, remainder, seen = [], [], set()
        for row in group:
            (remainder if row["group"] in seen else first).append(row)
            seen.add(row["group"])
        panels.extend((first + remainder)[:size])
    if not audible or not clean:
        raise ValueError("Development lacks audible routes or clean presets on its first transfer view")
    return panels


def tensors(rows, device):
    target, counts = graphs([row["graph"] for row in rows], device)
    current, live = graphs([row["current"] for row in rows], device)
    action = torch.as_tensor([record["action"][0] for record in rows], device=device)
    row_index = torch.as_tensor([record["action"][1] for record in rows], device=device)
    fields = torch.as_tensor([record["action"][2] or [0.] * 6 for record in rows], dtype=torch.float32, device=device)
    feedback = torch.as_tensor(np.stack([row["feedback"] for row in rows]), device=device)
    return inputs(rows, device), target, counts, current, live, action, row_index, fields, feedback


def block(state, arrays, end, progress, clock, stop):
    batch, target, counts, current, live, action, row_index, fields, feedback = arrays
    model = state.model
    model.train()
    start = monotonic()
    while monotonic() < end:
        if stop.exists():
            raise InterruptedError("Worker stop requested")
        indices = torch.randint(len(target), (BATCH,), generator=state.rng).to(target.device)
        features = batch.take(indices)
        if model.arm == "one_pass":
            loss = one_pass_loss(model(features), target[indices], counts[indices])
        else:
            heard = feedback[indices] if model.arm == "listening" else torch.zeros_like(feedback[indices])
            predictions = model(features, current[indices], live[indices], heard)
            loss = editor_loss(predictions, action[indices], row_index[indices], fields[indices])
        state.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        state.optimizer.step()
        state.updates += 1
        if state.updates % 16 == 0:
            value = loss.detach().item()
            if not math.isfinite(value):
                raise RuntimeError(f"{model.arm} had nonfinite training loss")
            progress.update(min(progress.total, int(monotonic() - clock)), message=f"{model.arm} · update {state.updates}")
    state.seconds += monotonic() - start


def snapshot(states, elapsed, duration, round_id, anchors, best):
    payload = {}
    for key, state in states.items():
        payload[key] = {name: getattr(state, name) for name in ("updates", "seconds", "best", "stale", "threshold", "trace")}
        payload[key].update(model=state.model.state_dict(), optimizer=state.optimizer.state_dict(), rng=state.rng.get_state())
    return {"states": payload, "seconds": elapsed, "validation": duration, "round": round_id,
            "anchors": anchors, "best": best}


def fit(args, data, render, progress):
    device = torch.device(args.device)
    train = tensors(data["train"], device)
    dev = balanced_dev(data["dev"])
    dev_inputs = inputs(dev, device)
    calibration_set = inputs(data["dev"], device)
    states = {}
    for arm in ARMS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = RouteModel(arm).to(device)
            states[f"{arm}:{seed}"] = State(model, torch.optim.AdamW(model.parameters(), lr=RATE),
                                           torch.Generator().manual_seed(seed))
    output = args.output
    resume = output / "round-state.pt"
    round_id, elapsed, validate_time = 0, 0., 0.
    best, anchors = {}, {}
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        round_id, elapsed, validate_time = saved["round"], saved["seconds"], saved["validation"]
        best, anchors = saved["best"], saved["anchors"]
        for key, state in states.items():
            previous = saved["states"][key]
            state.model.load_state_dict(previous["model"])
            state.optimizer.load_state_dict(previous["optimizer"])
            state.rng.set_state(previous["rng"])
            for name in ("updates", "seconds", "best", "stale", "threshold", "trace"):
                setattr(state, name, previous[name])
    clock = monotonic() - elapsed
    deadline = clock + args.train_seconds
    native = NativePanel(args, dev, dev_inputs, render, locked=False, deadline=deadline)
    anchor_model = RouteModel("one_pass").to(device)

    def anchor_predictions(batch):
        predictions = {}
        anchor_model.eval()
        for seed in SEEDS:
            anchor_model.load_state_dict(anchors[seed]["model"])
            predictions[seed] = one_pass(anchor_model, batch, anchors[seed]["threshold"])[0]
        return predictions

    anchor_dev = anchor_predictions(dev_inputs) if anchors else {}
    progress.set("Round-robin training and native dev selection", args.train_seconds, 4)
    while any(state.stale < PATIENCE for state in states.values()):
        if (output / "stop.request").exists():
            raise InterruptedError("Worker stop requested")
        remaining = deadline - monotonic()
        reservation = max(90., 1.25 * validate_time)
        live = sum(state.stale < PATIENCE for state in states.values())
        block_seconds = min(args.block_seconds / len(SEEDS), (remaining - reservation) / live)
        if block_seconds < min(20., args.block_seconds / len(SEEDS)):
            break
        order = round_id % len(ARMS)
        round_id += 1
        for arm in ARMS[order:] + ARMS[:order]:
            for seed in SEEDS:
                key = f"{arm}:{seed}"
                state = states[key]
                if state.stale >= PATIENCE:
                    continue
                progress.update(int(monotonic() - clock), log=True, message=f"Round {round_id} · {key}")
                block(state, train, min(monotonic() + block_seconds, deadline - reservation), progress, clock,
                      output / "stop.request")
        if not anchors:
            for seed in SEEDS:
                model = states[f"one_pass:{seed}"].model
                threshold = calibrate(model, calibration_set, data["dev"])
                anchors[seed] = {"threshold": threshold,
                                 "model": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}}
            anchor_dev = anchor_predictions(dev_inputs)
        validate_start = monotonic()
        timed_out = False
        try:
            for key, state in states.items():
                if state.stale >= PATIENCE:
                    continue
                _, seed_str = key.split(":")
                if state.model.arm == "one_pass":
                    state.threshold = calibrate(state.model, calibration_set, data["dev"])
                scored = native.evaluate(state.model, f"dev/{round_id}/{key}", threshold=state.threshold,
                                         anchor=anchor_dev[int(seed_str)])
                score = selection(scored[max(scored)])
                improved = score < state.best - DELTA
                if improved:
                    state.best, state.stale = score, 0
                    best[key] = {"model": {k: v.detach().cpu().clone() for k, v in state.model.state_dict().items()},
                                 "round": round_id, "updates": state.updates, "score": score, "threshold": state.threshold}
                elif len(state.trace) + 1 > WARMUP:
                    state.stale += 1
                state.trace.append({"round": round_id, "updates": state.updates, "seconds": state.seconds,
                                    "score": score, "improved": improved, "stale": state.stale})
                progress.update(min(progress.total, int(monotonic() - clock)), log=True,
                                message=f"Round {round_id} · {key} · dev {score:.6g} · stale {state.stale}")
            validate_time = monotonic() - validate_start
        except TimeoutError:
            timed_out = True
        finally:
            atomic_torch_save(resume, snapshot(states, monotonic() - clock, validate_time, round_id, anchors, best))
            write_json(output / "curves.json", {key: state.trace for key, state in states.items()})
        if timed_out:
            break
    train_seconds = monotonic() - clock
    if set(best) != set(states):
        raise RuntimeError("The training clock expired before every model had a development checkpoint")
    test_start = monotonic()
    test_inputs = inputs(data["test"], device)
    test = NativePanel(args, data["test"], test_inputs, render, locked=True)
    common_start = anchor_predictions(test_inputs)
    outputs = {}
    progress.set("Score restored best checkpoints on held-out performances", len(states), 5)
    for index, (key, state) in enumerate(states.items(), 1):
        if (output / "stop.request").exists():
            raise InterruptedError("Worker stop requested")
        _, seed = key.split(":")
        chosen = best[key]
        state.model.load_state_dict(chosen["model"])
        evaluated = test.evaluate(state.model, f"test/{key}", threshold=chosen["threshold"],
                                  anchor=common_start[int(seed)])
        outputs[key] = {name: value for name, value in chosen.items() if name != "model"}
        outputs[key].update(total_updates=state.updates, early_stopped=state.stale >= PATIENCE,
                            cases={str(step): rows for step, rows in evaluated.items()})
        write_json(output / "test-progress.json", outputs)
        progress.update(index, log=True, message=key)
    write_json(output / "results.json", {"training_seconds": train_seconds, "test_seconds": monotonic() - test_start,
                                        "rounds": round_id, "arms": outputs,
                                        "dev_sample": [row["id"] for row in dev],
                                        "seeds": SEEDS})
