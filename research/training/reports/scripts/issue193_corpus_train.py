"""Round-robin time budget, native development selection, and locked test evaluation."""
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import permutations
import json
import math
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from obruxo_training.audit import write_json
from obruxo_training.trainer import atomic_torch_save
from issue193_corpus_data import CAP, DEST, DIRECT, SOURCES, insert, midi, parent, source, strip
from issue193_corpus_models import ARMS, STOP, Predictor, edit, flow_loss, graph_array, legal_graph, sample_flow, sequence
from issue193_corpus_prepare import distance, document, mel, stereo_features


BATCH = 16
LR = .0004
MIN_ROUNDS = 2
MIN_DELTA = 1e-6
SEEDS = (193, 733)
THRESHOLD = 2.
EDIT_STEPS = (0, 1, 2, 4)


@dataclass
class Arm:
    name: str
    seed: int
    model: Predictor
    optimizer: torch.optim.Optimizer
    rng: torch.Generator
    updates: int = 0
    seconds: float = 0.
    rounds: int = 0
    stale: int = 0
    best: float = math.inf
    trace: list = field(default_factory=list)


def tensors(rows, device):
    return tuple(torch.as_tensor(np.stack([row[key] for row in rows]), device=device)
                 for key in ("feature", "stereo", "lfos"))


def make_training(rows, device):
    inputs = tensors(rows, device)
    target = graph_array([row["graph"] for row in rows], device)
    current = graph_array([row["current"] for row in rows], device)
    feedback = torch.as_tensor(np.stack([row["feedback"] for row in rows]), device=device)
    sequence_labels = torch.tensor([sequence(row["graph"]) for row in rows], device=device)
    sequence_depths = F.pad(target[..., 1], (0, 1)).gather(1, sequence_labels)
    return inputs, target, current, feedback, sequence_labels, sequence_depths


def train_block(arm, data, end, stop, progress, overall):
    inputs, target, current, feedback, labels, depths = data
    model = arm.model
    model.train()
    beginning = monotonic()
    while monotonic() < end:
        if stop.exists():
            raise InterruptedError("Worker stop requested")
        indices = torch.randint(len(target), (BATCH,), generator=arm.rng).to(target.device)
        audio, stereo, lfos = (value[indices] for value in inputs)
        selected = target[indices]
        if arm.name == "autoregressive":
            expected = labels[indices]
            amounts = depths[indices]
            previous = F.pad(expected[:, :-1], (1, 0), value=STOP)
            previous_depths = F.pad(amounts[:, :-1], (1, 0))
            memory, _ = model.memory(audio, stereo, lfos)
            logits, predicted = model.ar(memory, previous, previous_depths)
            active = expected != STOP
            considered = F.pad(active[:, :-1], (1, 0), value=True)
            cross_entropy = F.cross_entropy(logits.transpose(1, 2), expected, reduction="none")
            depth_prediction = F.pad(predicted, (0, 1)).gather(2, expected[..., None]).squeeze(-1)
            loss = (cross_entropy * considered).sum() / considered.sum()
            loss += 2 * ((depth_prediction - amounts).square() * active).sum() / active.sum().clamp_min(1)
        elif arm.name == "flow":
            loss = flow_loss(model, audio, stereo, lfos, selected, arm.rng)
        else:
            condition = ({} if arm.name == "edge" else {"current": current[indices]})
            if arm.name == "render_editor":
                condition["feedback"] = feedback[indices]
            logits, amounts = model(audio, stereo, lfos, **condition)
            active = selected[..., 0]
            classification = F.binary_cross_entropy_with_logits(
                logits, active, pos_weight=logits.new_tensor(32.))
            depth = ((amounts - selected[..., 1]).square() * active).sum() / active.sum().clamp_min(1)
            loss = classification + 2 * depth
        arm.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        arm.optimizer.step()
        arm.updates += 1
        if arm.updates % 16 == 0:
            scalar = loss.detach().item()
            if not math.isfinite(scalar):
                raise RuntimeError(f"{arm.name} seed {arm.seed} produced nonfinite loss")
            progress.update(min(progress.total, int(monotonic() - overall)),
                            message=f"{arm.name} seed {arm.seed} · update {arm.updates} · loss {scalar:.5f}")
    arm.seconds += monotonic() - beginning


@torch.no_grad()
def predict(model, inputs, *, current=None, feedback=None):
    model.eval()
    if model.arm == "flow":
        rng = torch.Generator().manual_seed(4183)
        logits, amounts = sample_flow(model, *inputs, rng)
        return [legal_graph(logit, amount) for logit, amount in zip(logits, amounts, strict=True)]
    if model.arm == "autoregressive":
        memory, _ = model.memory(*inputs)
        token = torch.full((len(memory), 1), STOP, device=memory.device)
        depth = torch.zeros_like(token, dtype=torch.float32)
        graphs = [{} for _ in memory]
        finished = np.zeros(len(graphs), dtype=bool)
        # The grammar permits one copy per edge, no orphan depth link and no third source.
        for _ in range(CAP):
            logits, amounts = model.ar(memory, token, depth)
            scores, depths_np = logits[:, -1].cpu().numpy(), amounts[:, -1].cpu().numpy()
            next_token, next_depth = [], []
            for i, graph in enumerate(graphs):
                key, value = STOP, 0.
                origins = {source(edge) for edge in graph}
                if not finished[i]:
                    for edge in scores[i].argsort()[::-1]:
                        edge = int(edge)
                        if edge == STOP:
                            break
                        dependency = parent(edge)
                        if edge in graph or (dependency is not None and dependency not in graph):
                            continue
                        if len(origins) == 2 and source(edge) not in origins:
                            continue
                        key, value = edge, float(depths_np[i, edge])
                        graph[key] = value
                        break
                finished[i] = key == STOP
                next_token.append(key)
                next_depth.append(value)
            token = torch.cat((token, torch.tensor(next_token, device=token.device)[:, None]), 1)
            depth = torch.cat((depth, torch.tensor(next_depth, device=token.device)[:, None]), 1)
            if finished.all():
                break
        return graphs
    state = graph_array(current, inputs[0].device) if current is not None else None
    logits, depths = model(*inputs, current=state, feedback=feedback)
    logits = logits.cpu().numpy() - THRESHOLD
    depths = depths.cpu().numpy()
    proposals = [legal_graph(score, depth) for score, depth in zip(logits, depths, strict=True)]
    if current is None:
        return proposals
    revised = [edit(before, after, score, depth)
               for before, after, score, depth in zip(current, proposals, logits, depths, strict=True)]
    return revised


def exact_key(settings, slot):
    shape = {key: value for key, value in settings["lfos"][slot].items() if key != "name"}
    prefix = f"lfo_{slot + 1}_"
    knobs = {key.removeprefix(prefix): value for key, value in settings.items() if key.startswith(prefix)}
    return json.dumps([shape, knobs], sort_keys=True)


def route_stats(original, target, predicted):
    settings = original["settings"]
    keys = [exact_key(settings, slot) for slot in range(SOURCES)]
    active = sorted({source(edge) for edge in predicted})
    best = (-1, 0, 0., 0)
    for combination in permutations(range(SOURCES), len(active)):
        if any(keys[i] != keys[j] for i, j in zip(active, combination, strict=True)):
            continue
        mapping = dict(zip(active, combination, strict=True))
        def remap(edge):
            s = mapping[source(edge)]
            return s * len(DEST) + edge % len(DEST) if edge < DIRECT else DIRECT + DIRECT * s + remap(parent(edge))
        normalized = {remap(key): value for key, value in predicted.items()}
        errors = [abs(target[key] - normalized[key]) for key in target.keys() & normalized.keys()]
        nested_matches = sum(edge >= DIRECT for edge in target.keys() & normalized.keys())
        best = max(best, (len(errors), sum(error <= .15 for error in errors), -sum(errors), nested_matches))
    return dict(matched=best[0], complete=best[1], depth_absolute=-best[2],
                target_edges=len(target), predicted_edges=len(predicted),
                nested_target=sum(edge >= DIRECT for edge in target), nested_matched=best[3])


def render_predictions(render, rows, originals, predictions, views, label, deadline):
    result = []
    for offset in range(0, len(rows), 12):
        ttl = deadline - monotonic()
        if ttl < 2:
            raise TimeoutError("Development render deadline")
        jobs = [(f"{label}/{row['id']}/{view}", insert(originals[i], predictions[i]), midi(row["id"], view))
                for i, row in enumerate(rows[offset:offset + 12], offset) for view in views]
        result.extend(render(jobs, timeout=min(90., ttl)))
    return result


def roll_editor(arm, rows, originals, inputs, anchor, render, label, deadline):
    current = list(anchor)
    trajectories = {0: current}
    cached = {}
    for step in range(1, 5):
        feedback = None
        if arm.name == "render_editor":
            missing = [i for i, graph in enumerate(current) if (i, tuple(sorted(graph.items()))) not in cached]
            if missing:
                renders = render_predictions(render, [rows[i] for i in missing], [originals[i] for i in missing],
                                             [current[i] for i in missing], (0,), f"{label}/feedback{step}", deadline)
                for index, audio in zip(missing, renders, strict=True):
                    cached[index, tuple(sorted(current[index].items()))] = stereo_features(audio)
            feedback = torch.as_tensor(np.stack([cached[i, tuple(sorted(graph.items()))]
                                                 for i, graph in enumerate(current)]), device=inputs[0].device)
        current = predict(arm.model, inputs, current=current, feedback=feedback)
        trajectories[step] = current
    return trajectories


def native_score(rows, originals, predictions, render, label, deadline):
    views = [panel["view"] for panel in rows[0]["panels"]]
    waveforms = iter(render_predictions(render, rows, originals, predictions, views, label, deadline))
    result = []
    for row, original, graph in zip(rows, originals, predictions, strict=True):
        stats = route_stats(original, row["graph"], graph)
        for panel in row["panels"]:
            audio = next(waveforms)
            error = distance(panel["mel"], mel(audio)) if audio is not None else None
            result.append({"id": row["id"], "family": sha256(row["family"].encode()).hexdigest()[:12],
                           "view": panel["view"], "mel": error, "no_routes": panel["no_routes"],
                           "oracle": panel["oracle"], "graph": graph, **stats})
    return result


def selection(result):
    # Acoustic routing recovery is primary. Silence/rejection takes a penalty, including on clean presets.
    # Equal weighting keeps the number of empty controls from suppressing the routed panel.
    active, inactive = [], []
    for rec in result:
        error = rec["mel"] if rec["mel"] is not None else max(.001, 2 * rec["no_routes"])
        (active if rec["target_edges"] else inactive).append(error)
    return float(np.mean([np.mean(group) for group in (active, inactive) if group]))


def assess(arm, rows, originals, inputs, anchor, render, label, deadline, test=False):
    if arm.name in ("editor", "render_editor"):
        trajectory = roll_editor(arm, rows, originals, inputs, anchor, render, label, deadline)
    else:
        trajectory = {0: predict(arm.model, inputs)}
    steps = ([step for step in EDIT_STEPS if step in trajectory] if test else [max(trajectory)])
    result = {step: native_score(rows, originals, trajectory[step], render, f"{label}/step{step}", deadline)
              for step in steps}
    return trajectory, result


def fit_and_test(args, data, render, progress):
    records = data["records"]
    if len(records["train"]) <= 1000 or any(not any(row["graph"] for row in records[fold]) for fold in ("dev", "test")):
        raise RuntimeError("Native qualification left at most 1,000 training recordings or no routed development/test preset")
    device = torch.device(args.device)
    datasets = {fold: tensors(records[fold], device) for fold in ("dev", "test")}
    training = make_training(records["train"], device)
    bases = {fold: [strip(document(args.corpus, row)) for row in records[fold]] for fold in ("dev", "test")}
    arms = {}
    for name in ARMS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = Predictor(name).to(device)
            arms[name, seed] = Arm(name, seed, model, torch.optim.AdamW(model.parameters(), lr=LR),
                                   torch.Generator().manual_seed(seed))
    output = args.output
    source_rows = {row["id"]: row for row in json.loads((output / "scan.json").read_text(encoding="utf-8"))["rows"]}
    train_ids = {row["id"] for row in records["train"]}
    diversity = {"native_routed_train_roots": sum(bool(source_rows[key]["graph"]) for key in train_ids),
                 "distinct_routing_topologies": len({tuple(sorted(row["graph"])) for row in records["train"]}),
                 "distinct_preset_and_augmented_graphs": len({(row["id"], tuple(sorted(row["graph"].items())))
                                                             for row in records["train"]}),
                 "train_split_families": len({source_rows[key]["family"] for key in train_ids})}
    write_json(output / "training-diversity.json", diversity)
    resume_path = output / "round-state.pt"
    round_id, prior_validation, elapsed = 0, 0., 0.
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        round_id, prior_validation, elapsed = state["round"], state["validation_seconds"], state["seconds"]
        for key, arm in arms.items():
            saved = state["arms"][f"{key[0]}:{key[1]}"]
            arm.model.load_state_dict(saved["model"])
            arm.optimizer.load_state_dict(saved["optimizer"])
            arm.rng.set_state(saved["rng"])
            for name in ("updates", "seconds", "rounds", "stale", "best", "trace"):
                setattr(arm, name, saved[name])
        anchor_models = torch.load(output / "editor-anchors.pt", map_location="cpu", weights_only=True)
        temporary = Predictor("edge").to(device)
        frozen_anchor = {}
        for seed, saved in anchor_models.items():
            temporary.load_state_dict(saved)
            frozen_anchor[seed] = predict(temporary, datasets["dev"])
        del temporary
    start = monotonic() - elapsed
    deadline = start + args.seconds
    progress.set("Round-robin routing training and native checkpoint selection", args.seconds, 3)
    while any(arm.stale < args.patience for arm in arms.values()):
        remaining = deadline - monotonic()
        validation_reserve = max(45., prior_validation * 1.35)
        pending = sum(arm.stale < args.patience for arm in arms.values())
        block = min(args.block_seconds / len(SEEDS), (remaining - validation_reserve) / pending)
        if block < min(20., args.block_seconds / 2):
            break
        offset = round_id % len(ARMS)
        round_id += 1
        for name in ARMS[offset:] + ARMS[:offset]:
            for seed in SEEDS:
                arm = arms[name, seed]
                if arm.stale >= args.patience:
                    continue
                progress.update(int(monotonic() - start), log=True, message=f"Round {round_id} · {name} · seed {seed}")
                end = min(monotonic() + block, deadline - validation_reserve)
                train_block(arm, training, end, output / "stop.request", progress, start)
        check_start = monotonic()
        # Freeze each editor's validation anchor once per seed so A's continuing training cannot move the target.
        if round_id == 1:
            anchor_models = {seed: {key: value.detach().cpu().clone() for key, value in arms["edge", seed].model.state_dict().items()}
                             for seed in SEEDS}
            frozen_anchor = {seed: predict(arms["edge", seed].model, datasets["dev"]) for seed in SEEDS}
            atomic_torch_save(output / "editor-anchors.pt", anchor_models)
        try:
            for (name, seed), arm in arms.items():
                if arm.stale >= args.patience:
                    continue
                _, result = assess(arm, records["dev"], bases["dev"], datasets["dev"], frozen_anchor[seed],
                                   render, f"dev/{round_id}/{name}/{seed}", deadline)
                score = selection(result[max(result)])
                arm.rounds += 1
                improved = score < arm.best - MIN_DELTA
                if improved:
                    arm.best, arm.stale = score, 0
                    atomic_torch_save(output / f"best-{name}-{seed}.pt",
                                      {"model": arm.model.state_dict(), "round": round_id, "loss": score,
                                       "updates": arm.updates})
                elif arm.rounds > MIN_ROUNDS:
                    arm.stale += 1
                arm.trace.append(dict(round=round_id, seconds=arm.seconds, updates=arm.updates, mel=score,
                                      improved=improved, stale=arm.stale))
                progress.update(int(monotonic() - start), log=True,
                                message=f"Round {round_id} · {name} {seed} · dev {score:.6g} · stale {arm.stale}")
            prior_validation = monotonic() - check_start
        except TimeoutError:
            break
        finally:
            write_json(output / "curves.json", {f"{name}:{seed}": arm.trace for (name, seed), arm in arms.items()})
            state = {}
            for (name, seed), arm in arms.items():
                state[f"{name}:{seed}"] = {
                    key: getattr(arm, key) for key in ("updates", "seconds", "rounds", "stale", "best", "trace")
                } | {"model": arm.model.state_dict(), "optimizer": arm.optimizer.state_dict(), "rng": arm.rng.get_state()}
            atomic_torch_save(resume_path, {"round": round_id, "validation_seconds": prior_validation,
                                           "seconds": monotonic() - start, "arms": state})
    duration = monotonic() - start
    checkpoints = {key: output / f"best-{key[0]}-{key[1]}.pt" for key in arms}
    if not all(path.is_file() for path in checkpoints.values()):
        raise RuntimeError("Training deadline expired before every arm had a native development checkpoint")
    test_start = monotonic()
    progress.set("Score best development checkpoints on locked test performances", len(arms), 4)
    anchor_test = {}
    for seed in SEEDS:
        anchor_model = Predictor("edge").to(device)
        anchor_model.load_state_dict(anchor_models[seed])
        anchor_test[seed] = predict(anchor_model, datasets["test"])
    results = {}
    for i, ((name, seed), arm) in enumerate(arms.items(), 1):
        best = torch.load(checkpoints[name, seed], map_location="cpu", weights_only=True)
        arm.model.load_state_dict(best["model"])
        _, result = assess(arm, records["test"], bases["test"], datasets["test"], anchor_test[seed],
                           render, f"test/{name}/{seed}", math.inf, test=True)
        results[f"{name}:{seed}"] = {k: v for k, v in best.items() if k != "model"} | {
            "cases": result, "updates": arm.updates, "best_updates": best["updates"], "train_seconds": arm.seconds,
            "early_stopped": arm.stale >= args.patience,
        }
        progress.update(i, log=True, message=f"{name} · seed {seed}")
    write_json(output / "results.json", {"train_loop_seconds": duration, "test_seconds": monotonic() - test_start,
                                        "rounds": round_id,
                                        "case_groups": {fold: len({row["family"] for row in records[fold]})
                                                        for fold in ("dev", "test")},
                                        "arms": results, "seeds": SEEDS})
