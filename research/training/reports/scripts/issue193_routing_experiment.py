"""Feature extraction, matched training and native scoring for Issue 193."""

from collections import Counter
from copy import deepcopy
from functools import lru_cache
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from frozen_retrieval.encoders import load_adapter, load_checkpoint_lock, resolve_checkpoint
from obruxo_training.audit import write_json
from obruxo_training.reconstruction_metrics import MEL_SIZES, _mel, _stft
from obruxo_training.trainer import atomic_torch_save

from issue174_heads import read_tokens, reduce_grid
from issue193_routing_data import AMOUNT_CAP, COUNTS, FAMILIES, SEED, SLOTS
from issue193_routing_heads import Decoder, predict, route_cost, supervised, targets
from run_issue193_routing import audio_path, guard, read, verified_audio, write_once

UPDATES = 240
BATCH = 16
CANDIDATES = 4
POST_ROOTS = 30
POST_EPOCHS = 5
POST_BATCH = 6
LR = .001
POST_LR = .00025
ARMS = {"autoregressive": True, "parallel": False}
MEL_BATCH = 4


def features_for(args, rows, progress, *, prior_cache=None):
    root = args.checkpoint_root.resolve()
    lock = load_checkpoint_lock(root / "checkpoint-lock.json")
    checkpoint, entry, digest = resolve_checkpoint("clap_music", root, lock)

    reads = [(row, view) for row in rows for view in range(2 if row["split"] == "train" else 1)]
    progress.set("Verify receipts and extract frozen CLAP tokens", len(reads), 2)
    identities = [read(audio_path(args.output, row, view).with_suffix('.json'))['qa']['audio_float32_sha256']
                  for row, view in reads]
    cache = args.output / "features.pt"
    if cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if saved["audio_sha256"] != identities or saved["checkpoint_digest"] != digest:
            raise ValueError("cached CLAP features disagree with the recipe or checkpoint")
        values = saved["values"]
    else:
        reuse = {}
        if prior_cache is not None:
            prior = torch.load(prior_cache, map_location="cpu", weights_only=True)
            if prior["checkpoint_digest"] != digest:
                raise ValueError("prior CLAP cache was made with a different checkpoint")
            reuse = dict(zip(prior["audio_sha256"], prior["values"], strict=True))
        adapter = None
        values = []
        for index, ((row, view), identity) in enumerate(zip(reads, identities, strict=True), 1):
            guard(args.output)
            verified_audio(args.output, row, view)
            if identity in reuse:
                feature = reuse[identity]
            else:
                if adapter is None:
                    adapter = load_adapter("clap_music", checkpoint, entry, digest, checkpoint_root=root, device=args.device)
                grid, tokens = read_tokens(adapter, audio_path(args.output, row, view))
                feature = reduce_grid(grid, tokens)["temporal"]
            if feature.shape != (16, 2048) or not torch.isfinite(feature).all():
                raise ValueError("unexpected CLAP time-token tensor")
            values.append(feature)
            progress.update(index)
        values = torch.stack(values)
        atomic_torch_save(cache, {"audio_sha256": identities, "checkpoint_digest": digest, "values": values})
        del adapter
        if args.device == "xpu":
            torch.xpu.empty_cache()
    progress.update(len(reads))
    by_case = {(row["id"], view): value for (row, view), value in zip(reads, values, strict=True)}
    return by_case, digest


def take(target, indices):
    return {key: item[indices] for key, item in target.items()}


def optimize(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()


def fit(args, features, train, development, progress, *, snapshot=None, updates=UPDATES, initial=None, lr=LR, seed=SEED):
    audio = torch.stack([features[row["id"], view] for row in train for view in (0, 1)]).to(args.device)
    labels = targets([row["patch"] for row in train for _ in range(2)], args.device)
    dev_audio = torch.stack([features[row["id"], 0] for row in development]).to(args.device)
    dev_labels = targets([row["patch"] for row in development], args.device)
    traces, models = {}, {}
    progress.set("Train matched supervised decoders", updates * len(ARMS), 3)
    for arm_index, (name, autoregressive) in enumerate(ARMS.items()):
        start = perf_counter()
        torch.manual_seed(seed)
        model = Decoder(audio.shape[-1], autoregressive).to(args.device)
        if initial is not None:
            model.load_state_dict(torch.load(initial / f"{name}-supervised.pt", map_location="cpu", weights_only=True))
            if snapshot is not None:
                snapshot(name, 0, model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        rng = torch.Generator().manual_seed(seed)
        order = torch.cat([torch.randperm(len(audio), generator=rng)
                           for _ in range(1 + updates * BATCH // len(audio))])
        trace = []
        for step, cpu_indices in enumerate(order[:updates * BATCH].split(BATCH), 1):
            guard(args.output)
            indices = cpu_indices.to(args.device)
            loss = supervised(model, audio[indices], take(labels, indices))
            optimize(model, optimizer, loss)
            if step == 1 or step % 30 == 0:
                with torch.no_grad():
                    dev = supervised(model, dev_audio, dev_labels).item()
                trace.append({"update": step, "train_loss": loss.item(), "dev_teacher_forced_loss": dev})
            if snapshot is not None:
                snapshot(name, step, model)
            progress.update(arm_index * updates + step)
        model.eval()
        atomic_torch_save(args.output / f"{name}-supervised.pt", model.state_dict())
        traces[name] = {"parameters": sum(p.numel() for p in model.parameters()), "trace": trace,
                        "fit_seconds": perf_counter() - start}
        models[name] = model
    write_json(args.output / "learning-curves.json", traces)
    return models


def mel_features(audio):
    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError("native scoring requires stereo waveforms")
    samples = audio.T[None]
    return [np.log1p(np.abs(_stft(samples, size)[0]) @ _mel(size).T) for size in MEL_SIZES]


def edge_labels(patch):
    rows = patch["routes"]
    edges = {}
    for source, destination, amount in rows:
        endpoint = destination if destination < AMOUNT_CAP else ("depth", *rows[destination - AMOUNT_CAP][:2])
        edges[source, endpoint] = amount
    return edges


def route_stats(reference, predicted):
    expected, observed = edge_labels(reference), edge_labels(predicted)
    common = expected.keys() & observed.keys()
    errors = [abs(expected[key] - observed[key]) for key in common]
    return {"matched": len(common), "expected": len(expected), "predicted": len(observed),
            "complete_with_amount": sum(error <= .15 for error in errors),
            "absolute_amount_error_sum": sum(errors), "exact_topology": expected.keys() == observed.keys()}


def evaluate(args, rows, jobs, render, progress, stage, title, *, reference_output=None):
    output = args.output
    progress.set(title, len(jobs), stage)
    by_id = {row["id"]: row for row in rows}

    @lru_cache(maxsize=12)
    def reference(case):
        return mel_features(verified_audio(reference_output or output, by_id[case], 1))

    results = []
    for start in range(0, len(jobs), MEL_BATCH):
        guard(output)
        batch = jobs[start:start + MEL_BATCH]
        outcomes = render([(f"{name}/{case}", patch, by_id[case]["midi"][1]) for name, case, patch in batch])
        for (name, case, patch), (audio, receipt) in zip(batch, outcomes, strict=True):
            row = by_id[case]
            record = {"arm": name, "case": case, "split": row["split"], "family": row["patch"]["family"],
                      "patch": patch, "receipt_status": receipt["status"],
                      **route_stats(row["patch"], patch)}
            if audio is None:
                progress.failures += 1
                record.update(mel=None, error=receipt.get("message", "native QA failure"))
            else:
                values = [np.mean(np.abs(target - estimate), dtype=np.float64)
                          for target, estimate in zip(reference(case), mel_features(audio), strict=True)]
                record["mel"] = float(np.mean(values))
                record["request_id"] = receipt["provenance"]["request_id"]
            results.append(record)
        progress.update(len(results))
    return results


def candidate_jobs(model, rows, features, *, prefix, count, device):
    jobs = []
    for row in rows:
        audio = features[row["id"], 0][None].to(device)
        for index in range(count):
            rng = Random(f"{SEED}:{prefix}:{row['id']}:{index}") if index else None
            patch = predict(model, audio, rng)
            jobs.append((f"{prefix}-{index}" if count > 1 else prefix, row["id"], patch))
    return jobs


def summary(records):
    valid = [row["mel"] for row in records if row["mel"] is not None]
    tp, expected, predicted, matches = (sum(row[key] for row in records) for key in
                                       ("matched", "expected", "predicted", "complete_with_amount"))
    return {"total": len(records), "native_accepted": len(valid), "mean_mel": float(np.mean(valid)) if valid else None,
            "matched_routes": tp, "target_routes": expected, "predicted_routes": predicted,
            "route_precision": tp / predicted if predicted else None, "route_recall": tp / expected if expected else None,
            "route_f1": 2 * tp / (predicted + expected) if predicted + expected else None,
            "complete_route_recall": matches / expected if expected else None,
            "matched_route_amount_mae": sum(row["absolute_amount_error_sum"] for row in records) / tp if tp else None,
            "exact_topologies": sum(row["exact_topology"] for row in records)}


def paired(records, arm, baseline):
    index = {(row["arm"], row["case"]): row["mel"] for row in records}
    values = np.array([row["mel"] - index[baseline, row["case"]] for row in records
                       if row["arm"] == arm and row["mel"] is not None and index.get((baseline, row["case"])) is not None])
    if not len(values):
        return None
    bootstrap = np.random.default_rng(SEED).choice(values, size=(4000, len(values))).mean(1)
    return {"count": len(values), "mean_delta": float(values.mean()),
            "interval95": np.quantile(bootstrap, (.025, .975)).tolist(), "lower": int((values < 0).sum())}


def post_fits(args, initial, features, selected, pair_examples, progress, *, snapshot=None, stage=6):
    models = {}
    case_features = torch.stack([features[row["id"], 0] for row in selected]).to(args.device)
    observed = targets([row["patch"] for row in selected], args.device)
    preferred = targets([pair_examples[row["id"]][0]["patch"] for row in selected], args.device)
    rejected = targets([pair_examples[row["id"]][1]["patch"] for row in selected], args.device)
    per_arm = POST_EPOCHS * ((len(selected) + POST_BATCH - 1) // POST_BATCH)
    progress.set("Fit matched label and native-preference continuations", per_arm * 2, stage)
    updates = 0
    for arm_index, name in enumerate(("label-continuation", "audio-preference")):
        model = deepcopy(initial)
        model.audio.requires_grad_(False)
        model.patch.requires_grad_(False)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=POST_LR)
        for _ in range(POST_EPOCHS):
            for batch in torch.arange(len(selected), device=args.device).split(POST_BATCH):
                guard(args.output)
                audio = case_features[batch]
                if name == "label-continuation":
                    loss = supervised(model, audio, take(observed, batch), routing_only=True)
                else:
                    encoded = model.encode(audio)
                    best, worst = take(preferred, batch), take(rejected, batch)
                    pos = route_cost(model.route_outputs(encoded, best["routes"]), best, model.autoregressive)
                    neg = route_cost(model.route_outputs(encoded, worst["routes"]), worst, model.autoregressive)
                    loss = -F.logsigmoid(2 * (neg - pos)).mean()
                optimize(model, opt, loss)
                updates += 1
                if snapshot is not None:
                    snapshot(name, updates - arm_index * per_arm, model)
                progress.update(updates)
        atomic_torch_save(args.output / f"{name}.pt", model.state_dict())
        models[name] = model.eval()
    return models, per_arm


def compare(args, rows, render, progress, memory):
    start = perf_counter()
    torch.set_num_threads(2)
    plan = {"seed": SEED, "counts": COUNTS, "native_slots": list(SLOTS), "device": args.device,
            "supervised_updates": UPDATES, "batch": BATCH, "candidate_count": CANDIDATES,
            "post_training_roots": POST_ROOTS, "post_epochs": POST_EPOCHS, "post_batch": POST_BATCH,
            "supervised_lr": LR, "post_lr": POST_LR, "workers": args.workers,
            "selection": "fewest rejected development renders, then lowest changed-MIDI MEL",
            "primary": "changed-MIDI original-level multi-resolution MEL-log1p",
            "post_training": "same checkpoint, selected roots and step count; route weights only"}
    write_once(args.output / "experiment-plan.json", plan)
    train, development, test = ([row for row in rows if row["split"] == split] for split in COUNTS)
    features, checkpoint_digest = features_for(args, rows, progress)
    models = fit(args, features, train, development, progress)
    jobs = [job for name, model in models.items()
            for job in candidate_jobs(model, development, features, prefix=name, count=1, device=args.device)]
    dev = evaluate(args, development, jobs, render, progress, 4, "Score supervised decoders on changed development MIDI")
    dev_summary = {name: summary([row for row in dev if row["arm"] == name]) for name in models}
    winner = min(models, key=lambda name: (-dev_summary[name]["native_accepted"],
                                         dev_summary[name]["mean_mel"] if dev_summary[name]["mean_mel"] is not None else np.inf))
    write_json(args.output / "development.json", {"selected": winner, "summary": dev_summary, "cases": dev})

    # Sample the same number from each authored family before examining render outcomes.
    groups = {family: [row for row in train if row["patch"]["family"] == family] for family in FAMILIES}
    roster = [row for family in FAMILIES for row in groups[family][:POST_ROOTS // len(FAMILIES)]]
    jobs = candidate_jobs(models[winner], roster, features, prefix="reward", count=CANDIDATES, device=args.device)
    scored = evaluate(args, roster, jobs, render, progress, 5, "Render training candidates and rank native audio")
    write_json(args.output / "training-candidates.json", scored)
    pair_examples = {}
    for row in roster:
        eligible = sorted((item for item in scored if item["case"] == row["id"] and item["mel"] is not None),
                          key=lambda item: item["mel"])
        if len(eligible) >= 2 and eligible[-1]["mel"] - eligible[0]["mel"] > 1e-8:
            pair_examples[row["id"]] = (eligible[0], eligible[-1])
    if not pair_examples:
        raise RuntimeError("native training candidates supplied no distinct ranked pairs")
    used = [row for row in roster if row["id"] in pair_examples]
    continued, post_updates = post_fits(args, models[winner], features, used, pair_examples, progress)

    jobs = [job for name, model in {**models, **continued}.items()
            for job in candidate_jobs(model, test, features, prefix=name, count=1, device=args.device)]
    jobs.extend(candidate_jobs(models[winner], test, features, prefix="sampled", count=CANDIDATES, device=args.device))
    for row in test:
        reference = row["patch"]
        jobs.extend((("source-round-trip", row["id"], reference),
                     ("source-base-no-routes", row["id"], {**reference, "routes": []})))
    test_records = evaluate(args, test, jobs, render, progress, 7, "Score held-out routes, native audio and candidate headroom")
    write_json(args.output / "heldout-cases.json", test_records)
    summaries = {name: summary([row for row in test_records if row["arm"] == name])
                 for name in (*models, *continued, "source-round-trip", "source-base-no-routes")}
    greedy_sample = [row for row in test_records if row["arm"] == "sampled-0"]
    best_sample = []
    for row in test:
        group = [item for item in test_records if item["case"] == row["id"] and item["arm"].startswith("sampled")]
        best_sample.append(min(group, key=lambda item: item["mel"] if item["mel"] is not None else np.inf))
    summaries.update({"sampled-first": summary(greedy_sample), "sampled-best": summary(best_sample)})
    final = {"plan": plan, "checkpoint_sha256": checkpoint_digest, "selected": winner,
             "development": dev_summary, "heldout": summaries,
             "paired": {"parallel_minus_autoregressive": paired(test_records, "parallel", "autoregressive"),
                        "audio_minus_labels": paired(test_records, "audio-preference", "label-continuation")},
             "post_updates_per_arm": post_updates, "post_roots_used": len(used),
             "test_family_counts": dict(Counter(row["patch"]["family"] for row in test)),
             "elapsed_fit_and_score_seconds": perf_counter() - start, "peak_rss_bytes": memory.peak_bytes}
    write_json(args.output / "results.json", final)
