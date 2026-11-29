"""Display the Issue 187 worker status without controlling the worker."""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk
from typing import NamedTuple


ADAPTERS = tuple(f"{arm}-{backbone}" for arm in ("latent", "generator")
                 for backbone in ("residual_mlp", "transformer"))
CONFIGURATION_NAMES = {
    "latent-residual_mlp": "Residual MLP + SAME-L",
    "latent-transformer": "Transformer + SAME-L",
    "generator-residual_mlp": "Residual MLP + Stable Audio 3 Medium",
    "generator-transformer": "Transformer + Stable Audio 3 Medium",
}
SMALL_CONFIGURATION_NAMES = {mode: label.replace("Stable Audio 3 Medium", "Stable Audio 3 Small Music")
                             .replace("SAME-L", "SAME-S") for mode, label in CONFIGURATION_NAMES.items()}
MAX_UPDATES = 6_000
CHECKPOINT_INTERVAL = 500
MAX_EVENT_GAP_SECONDS = 30 * 60
MILESTONES = tuple(range(0, MAX_UPDATES + 1, CHECKPOINT_INTERVAL))
ROUND_TARGETS = (1_500, 3_000, 4_500, MAX_UPDATES)
FAMILY_NAMES = {"medium": "Medium + SAME-L", "small": "Small Music + SAME-S"}
VALIDATION_METRICS = {
    "mel_log1p": "MEL-log1p ↓", "spectral_loss": "#185 spectral loss ↓", "stft_log1p": "STFT-log1p ↓",
    "ccpc": "CCPC (%) ↑", "si_sdr_db": "SI-SDR (dB) ↑", "cir_cosine": "CIR cosine ↑",
    "visqol_audio": "ViSQOL ↑", "mrstft": "MR-STFT ↓",
}
EMPTY_STATE = {"phase": "", "state": "upcoming", "completed": 0, "total": 0}


class TaskRow(NamedTuple):
    state: str = "Upcoming"
    progress: str = ""
    seconds: float | None = None
    note: str = ""


def read_document(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def tail_lines(path, count=5):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 8192))
            return stream.read().decode("utf-8", errors="replace").splitlines()[-count:]
    except OSError:
        return []


def set_dpi_awareness():
    if sys.platform == "win32":
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            pass


def read_timeline(output, updated_at, state=None, names=CONFIGURATION_NAMES):
    pattern = re.compile(r"^(\S+) (.*?): (\d+)/(\d+) \(([^)]+)\)")
    events, current_run = [], []
    paths = (output / "events.log", output.parent / "issue187-rescore" / "events.log")
    for path in paths:
        if not path.exists():
            continue
        source_events = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = pattern.match(line)
            if match:
                timestamp, phase, done, total, event_state = match.groups()
                timestamp = datetime.fromisoformat(timestamp)
                if timestamp <= updated_at:
                    source_events.append((timestamp, display_text(phase, names), int(done), int(total), event_state))
        receipt_starts = [index for index, item in enumerate(source_events)
                          if item[1] == "Stage 1 · Verify input receipts" and item[2] == 0]
        latest_receipt = receipt_starts[-1] if receipt_starts else None
        if path == paths[0]:
            current_run = source_events[latest_receipt:] if latest_receipt is not None else source_events
        events.extend(item for index, item in enumerate(source_events)
                      if item[1] != "Stage 1 · Verify input receipts" or latest_receipt is None
                      or index >= latest_receipt)
    records = summarize_phases(events, updated_at)
    if state:
        events.append((updated_at, display_text(state["phase"], names), state["completed"], state["total"], state["state"]))
    return records, describe_run_elapsed(current_run, updated_at), checkpoint_update_times(events, names)


def summarize_phases(events, end):
    events.sort(key=lambda item: item[0])
    records, active = {}, None

    def close(timestamp, completed=False):
        nonlocal active
        if active is None:
            return
        record = records.setdefault(active["phase"], {"seconds": 0., "complete": False,
                                                        "started": active["start"], "segments": 0})
        record["seconds"] += accounted_seconds(active["start"], timestamp)
        record["complete"] |= completed
        record["started"] = min(record["started"], active["start"])
        record["segments"] += 1
        active = None

    for timestamp, phase, done, total, state in events:
        completed = state == "complete" or (state == "running" and total > 0 and done >= total)
        if active:
            close(timestamp, completed=completed and active["phase"] == phase)
        if not completed and state == "running":
            active = {"phase": phase, "start": timestamp}
    if active:
        close(end)
    return records


def describe_run_elapsed(events, updated_at):
    if not events:
        return ""
    records = summarize_phases(events, updated_at)
    started = events[0][0]
    elapsed = sum(accounted_seconds(before[0], after[0]) for before, after in zip(events, events[1:]))
    elapsed += accounted_seconds(events[-1][0], updated_at)
    updates = sum(row["seconds"] for name, row in records.items()
                  if name.startswith("Stage 2 ·") and name.endswith(" updates"))
    validation = sum(row["seconds"] for name, row in records.items()
                     if name.startswith("Stage 2 ·") and " validation at " in name)
    clock = started.astimezone().strftime("%H:%M:%S")
    wall = f"Active time since {clock} · {format_elapsed(elapsed)}"
    if not (updates or validation):
        return wall
    other = elapsed - updates - validation
    return (f"{wall}\nOptimizer updates {format_elapsed(updates)} · Validation {format_elapsed(validation)}"
            f" · Other {format_elapsed(other)}")


def checkpoint_target(update):
    return ((update + CHECKPOINT_INTERVAL - 1) // CHECKPOINT_INTERVAL) * CHECKPOINT_INTERVAL


def accounted_seconds(start, end):
    """Exclude long silent gaps, which can include machine shutdown time."""
    seconds = max(0., (end - start).total_seconds())
    return seconds if seconds <= MAX_EVENT_GAP_SECONDS else 0.


def checkpoint_update_times(events, names=CONFIGURATION_NAMES):
    """Assign logged update intervals to their next validation milestone."""
    modes = {f"Stage 2 · {label} updates": mode for mode, label in names.items()}
    elapsed = {}
    for before, after in zip(events, events[1:]):
        mode = modes.get(before[1])
        if mode is None or before[4] != "running":
            continue
        validation_prefix = f"Stage 2 · {names[mode]} validation at "
        if after[1] == before[1] and after[2] > 0:
            target = checkpoint_target(after[2])
        elif after[1].startswith(validation_prefix):
            target = int(after[1].removeprefix(validation_prefix).replace(",", ""))
        else:
            continue
        key = (mode, target)
        elapsed[key] = elapsed.get(key, 0.) + accounted_seconds(before[0], after[0])
    return elapsed


def checkpoint_row(output, mode, target, report, state, records, update_times, names=CONFIGURATION_NAMES):
    label = names[mode]
    validation = f"Stage 2 · {label} validation at {target:,}"
    validation_seconds = records.get(validation, {}).get("seconds")
    training_seconds = update_times.get((mode, target))
    seconds = None
    if training_seconds is not None or validation_seconds is not None:
        seconds = (training_seconds or 0.) + (validation_seconds or 0.)
    phase = display_text(state["phase"], names)
    running = state["state"] == "running"
    done = state["completed"]
    saved = report.get("updates", 0)
    if (output / f"adapter-{mode}-{target}.pt").is_file() and (
        output / f"validation-{mode}-{target}.json").is_file():
        return "Complete", seconds
    if phase == validation and running:
        return "Validating", seconds
    if phase == f"Stage 2 · {label} updates" and running and target > 0:
        active_target = checkpoint_target(done or saved + 1)
        if active_target == target:
            return "Training", seconds
    if report.get("stopped") and target == checkpoint_target(max(1, saved)):
        return "Stopped", seconds
    if seconds is not None or (saved and (target <= saved or
                                         (saved % CHECKPOINT_INTERVAL and target == checkpoint_target(saved + 1)))):
        return "Checkpoint", seconds
    return "Upcoming", seconds


def plan_tree(names=CONFIGURATION_NAMES):
    def leaf(key, title, phase=None, artifact=None, decision=None):
        return {"id": key, "title": title, "phase": phase, "artifact": artifact, "decision": decision}

    stage1 = [leaf("receipts", "Verify input receipts", "Verify input receipts"),
              leaf("waves", "Restore validation audio", artifact="validation-waveforms")]
    for model in ("open-small", "same-s", "same-l", "same-l-embedded", "dac"):
        stage1.append({"id": model, "title": f"{model} codec", "children": [
            leaf(f"{model}-recon", "Recover missing reconstructions", f"Reconstruct with {model}",
                 artifact=f"../issue187-rescore/waveforms-{model}.json"),
            leaf(f"{model}-score", "Score waveform reconstruction", f"Score reconstruction with {model}",
                 artifact=f"../issue187-rescore/rescore-{model}.json"),
            leaf(f"{model}-cir", "Score CIR similarity", artifact=f"../issue187-rescore/cir-{model}.json"),
        ]})
    stage1.extend([
        leaf("stage1-results", "Save results; apply Stage 1 gate", artifact="stage1-published-receipt.json"),
    ])
    stage2 = [leaf("qualify-generator", "Select codec; qualify generator",
                   phase="-embedded", decision="stage1_selected"),
              leaf("latent-cache", "Cache decoder latents", "Cache decoder input latents")]
    for mode in ADAPTERS:
        name = names[mode]
        report = f"arm-{mode}.json"
        arm = [leaf(f"{mode}-load", "Initialize arm", f"Load {name} arm", artifact=report)]
        arm.extend({"id": f"{mode}-checkpoint-{step}", "checkpoint": (mode, step),
                    "title": f"Train to {step:,} updates and validate" if step else "Baseline validation · 0 updates"}
                   for step in MILESTONES)
        stage2.append({"id": f"{mode}-arm", "title": name, "children": arm})
    stage2.append(
        leaf("stage2-gate", "Compare to direct baseline; apply Stage 2 gate", artifact="stage2.json",
             decision="stage2_selected"),
    )
    stage3 = [leaf(f"stage3-{mode}", f"Optimize and render 192 cases · {names[mode]}",
                   f"Native Vital inversion with {names[mode]}", artifact=f"stage3-{mode}.json")
              for mode in ADAPTERS]
    stage3.append(leaf("stage3-summary", "Summarize inversion and diagnostics", artifact="stage3.json",
                       decision="stage3"))
    return [
        {"id": "stage1", "title": "Stage 1 · Codec and retrieval screening", "stage": 1,
         "children": stage1},
        {"id": "stage2", "title": "Stage 2 · Train and select adapters", "stage": 2,
         "children": stage2},
        {"id": "stage3", "title": "Stage 3 · Native Vital inversion", "stage": 3,
         "children": stage3},
    ]


def combined_plan_tree():
    medium, small = plan_tree(), plan_tree(SMALL_CONFIGURATION_NAMES)
    stage2, stage3 = [], []
    for family, plan in (("medium", medium), ("small", small)):
        setup = [{"id": "medium-qualification", "title": "Qualify Medium on XPU", "task": "medium-qualification"},
                 plan[1]["children"][1]]
        if family == "small":
            setup = [{"id": task, "title": title, "task": task}
                     for task, title in (("recovery", "Recover source audio on CPU"),
                                         ("cpu-cache", "Encode SAME-S latents on CPU"),
                                         ("xpu-slot", "Wait for the XPU"),
                                         ("qualification", "Qualify Small on XPU"))]
        rounds = {"id": "rounds", "title": "Matched validation rounds", "children": [
            {"id": f"round-{step}", "title": f"{step:,} updates", "round": step} for step in ROUND_TARGETS]}
        stage2.append({"id": family, "title": FAMILY_NAMES[family], "family": family,
                       "children": [*setup, rounds, *plan[1]["children"][2:]]})
        stage3.append({"id": f"{family}-inversion", "title": FAMILY_NAMES[family], "family": family,
                       "children": plan[2]["children"]})
    return [medium[0],
            {"id": "stage2", "title": medium[1]["title"], "children": stage2},
            {"id": "stage3", "title": medium[2]["title"], "children": stage3}]


def format_elapsed(seconds):
    if seconds is None:
        return "—"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02}m {seconds:02}s"
    if minutes:
        return f"{minutes}m {seconds:02}s"
    return f"{seconds}s"


def round_progress_text(output, decisions):
    target = decisions.get("stage2_round_target")
    if not target:
        return ""
    targets = decisions["stage2_round_targets"]
    names = decisions["stage2_round_configurations"]
    ready = validated_count(output, target, names)
    return (f"Round {targets.index(target) + 1} of {len(targets)} · {target:,} updates"
            f" · {ready}/{len(names)} configurations validated")


def validated_count(output, target, names=ADAPTERS):
    return sum((output / f"adapter-{name}-{target}.pt").is_file()
               and (output / f"validation-{name}-{target}.json").is_file() for name in names)


@lru_cache(maxsize=256)
def validation_metrics(path, version):
    return read_document(path).get("metrics", {})


def finite_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def read_curve_data(output, reports=None):
    curves = {key: {} for key in ("training", *VALIDATION_METRICS)}
    for mode in ADAPTERS:
        arm = reports[mode] if reports is not None else read_document(output / f"arm-{mode}.json")
        for row in arm.get("logs", []):
            step, loss = row.get("update"), finite_number(row.get("loss"))
            if isinstance(step, int) and 0 <= step <= MAX_UPDATES and loss is not None:
                curves["training"].setdefault(mode, {})[step] = loss
        for path in output.glob(f"validation-{mode}-*.json"):
            try:
                step = int(path.stem.rsplit("-", 1)[1])
                if not 0 <= step <= MAX_UPDATES:
                    continue
                stat = path.stat()
                metrics = validation_metrics(path, (stat.st_mtime_ns, stat.st_size))
            except (OSError, ValueError):
                continue
            for key in VALIDATION_METRICS:
                loss = finite_number(metrics.get(key))
                if loss is not None:
                    curves[key].setdefault(mode, {})[step] = loss
    for metric in curves.values():
        for mode, values in metric.items():
            metric[mode] = sorted(values.items())
    return curves


def read_learning_curves(output):
    data = read_curve_data(output)
    return {"training": data["training"], "validation": data["mel_log1p"]}


def display_text(value, names=CONFIGURATION_NAMES):
    for internal, display in names.items():
        value = value.replace(internal, display)
    return value


def recent_event_text(state, lines):
    updated = datetime.fromisoformat(state["updated_at"]).astimezone().strftime("%H:%M:%S")
    live = (f"{updated} {display_text(state['phase'])}: {state['completed']:,}/"
            f"{state['total']:,} ({state['state']})")
    recent = []
    for line in lines[-4:]:
        timestamp, separator, message = line.partition(" ")
        if separator:
            try:
                timestamp = datetime.fromisoformat(timestamp).astimezone().strftime("%H:%M:%S")
                line = f"{timestamp} {message}"
            except ValueError:
                pass
        recent.append(display_text(line))
    return "\n".join((live, *recent))


class RunView(NamedTuple):
    output: Path
    names: dict
    state: dict
    decisions: dict
    records: dict
    update_times: dict
    elapsed: str
    reports: dict


def read_run(output, names):
    state = read_document(output / "status.json") or EMPTY_STATE
    records, elapsed, timings = {}, "", {}
    if state.get("updated_at"):
        records, elapsed, timings = read_timeline(output, datetime.fromisoformat(state["updated_at"]), state, names)
    return RunView(output, names, state, read_document(output / "decisions.json"), records, timings, elapsed,
                   {mode: read_document(output / f"arm-{mode}.json") for mode in ADAPTERS})


def progress_text(done, total, units=""):
    return f"{done:,} / {total:,}{' ' + units if units else ''}" if total else ""


def run_task(view, units, *, completed=False):
    state = view.state
    status = {"running": "In progress", "failed": "Failed", "blocked": "Blocked",
              "blocked_qualification": "Failed", "qualified": "Complete", "complete": "Complete"}.get(
                  state["state"], "Upcoming")
    seconds = sum(record["seconds"] for record in view.records.values()) if view.records else None
    note = state.get("message") or state["phase"].removeprefix("Stage 1 · ").removeprefix("Stage 2 · ")
    return TaskRow("Complete" if completed else status, progress_text(state["completed"], state["total"], units),
                   seconds, note)


def small_preparation(study, recovery, now):
    launch = read_document(recovery / "launch.json")
    result_path = recovery / "recovery.json"
    result = read_document(result_path)
    target = result.get("planned", launch.get("missing_clips", 0))
    recovery_row = TaskRow()
    if result or launch:
        if result:
            done = result["recovered"]
            status = "Complete" if done == target and not result.get("missing") else "Failed"
            ended_at = datetime.fromtimestamp(result_path.stat().st_mtime, timezone.utc)
            note = "" if status == "Complete" else "Some clips did not match their original Vital receipts."
        else:
            reused = launch.get("already_verified_clips", 0)
            done = max(0, min(target, sum(1 for _ in recovery.glob("*.npy")) - reused))
            status, ended_at, note = "In progress", now, "Replaying original Vital worker sessions on CPU."
        started_at = launch.get("started_at")
        seconds = (ended_at - datetime.fromisoformat(started_at)).total_seconds() if started_at else None
        recovery_row = TaskRow(status, progress_text(done, target, "clips"), seconds, note)

    cache_view = read_run(study / "prepared", SMALL_CONFIGURATION_NAMES)
    cache = read_document(cache_view.output / "latent-cache.json")
    ready = cache.get("encoder_device") == "cpu" and cache.get("pairs") == 2174
    cache_row = run_task(cache_view, "pairs", completed=ready)
    cache_row = cache_row._replace(
        progress=progress_text(cache["pairs"], cache["pairs"], "pairs") if ready else cache_row.progress)
    if recovery_row.state == "Failed" and cache_row.state == "Upcoming":
        cache_row = TaskRow("Blocked", note="Source audio recovery must finish first.")

    qualification_view = read_run(study / "qualification", SMALL_CONFIGURATION_NAMES)
    qualified = qualification_view.decisions.get("qualified_configurations", [])
    qualification = run_task(qualification_view, "", completed=set(qualified) == set(ADAPTERS))
    if qualification_view.decisions.get("stage2") == "blocked_qualification":
        qualification = qualification._replace(state="Failed", note="Small XPU qualification did not pass.")
    if qualified or qualification.state == "In progress":
        count = len(qualified) if qualified else validated_count(qualification_view.output, 1)
        qualification = qualification._replace(progress=progress_text(count, len(ADAPTERS), "qualified"))

    receipts = list(study.glob("queue*-launch.json"))
    receipt = read_document(max(receipts, key=lambda path: path.stat().st_mtime_ns)) if receipts else {}
    errors = tail_lines(study / receipt.get("stderr", "queue.stderr.log"))
    reason = next((line.strip() for line in reversed(errors) if line.strip()), "")
    if qualification.state not in ("Upcoming",):
        slot = TaskRow("Complete", note="Small obtained the XPU.")
    elif cache_row.state in ("Failed", "Blocked"):
        slot = TaskRow("Blocked", note="The CPU latent cache must pass before XPU qualification.")
    elif ready:
        schedule = read_document(study / "schedule.json")
        slot = (TaskRow("Blocked", note=schedule.get("message", reason)) if schedule.get("state") == "failed" or reason
                else TaskRow("Waiting", note=schedule.get("message") or "Small is queued behind Medium."))
    else:
        slot = TaskRow()
    if qualification.state == "Upcoming" and slot.state == "Blocked":
        qualification = TaskRow("Blocked", note=slot.note)
    return {"recovery": recovery_row, "cpu-cache": cache_row, "xpu-slot": slot, "qualification": qualification}


def aggregate_rows(children):
    states = {row.state for row in children}
    seconds = [row.seconds for row in children if row.seconds is not None]
    if states == {"Complete"}:
        state = "Complete"
    elif states & {"In progress", "Training", "Validating"}:
        state = "In progress"
    elif "Failed" in states:
        state = "Failed"
    elif "Stopped" in states:
        state = "Stopped"
    elif "Blocked" in states:
        state = "Blocked"
    elif "Waiting" in states:
        state = "Waiting"
    elif states & {"Complete", "Checkpoint"}:
        state = "Checkpoint"
    elif states <= {"Skipped", "Not run"} and states:
        state = "Skipped"
    else:
        state = "Upcoming"
    note = next((row.note for row in children if row.state == state and row.note), "")
    return TaskRow(state, seconds=sum(seconds) if seconds else None, note=note)


def checkpoint_task(view, mode, target):
    state, report = view.state, view.reports[mode]
    label, elapsed = checkpoint_row(view.output, mode, target, report, state, view.records,
                                    view.update_times, view.names)
    if label == "Training":
        progress = progress_text(state["completed"] or report.get("updates", 0), target, "updates")
    elif label == "Validating":
        progress = progress_text(state["completed"], state["total"], "clips")
    elif label == "Checkpoint" and 0 < report.get("updates", 0) < target:
        progress = progress_text(report["updates"], target, "updates")
    else:
        progress = ""
    return TaskRow(label, progress, elapsed, (report.get("stopped") or "") if label == "Stopped" else "")


def selected_series(data, metric, family="All families", path="All paths"):
    return {(key, mode): curves.get(metric, {}).get(mode, [])
            for key, curves in data.items() if family in ("All families", FAMILY_NAMES[key])
            for mode in ADAPTERS if path == "All paths" or mode.startswith("latent-" if path == "Decoder" else "generator-")}


def walk_tree(specs, family, parent=""):
    for node in specs:
        scope = node.get("family", family)
        iid = f"{parent}/{node['id']}" if parent else node["id"]
        yield iid, parent, scope, node
        yield from walk_tree(node.get("children", []), scope, iid)


def existing_task(node, view, children):
    key, state, decisions = node["id"], view.state, view.decisions
    phase = display_text(state["phase"], view.names) if state["state"] == "running" else ""
    if "stage" in node:
        stage = node["stage"]
        current = state.get("stage_index", 0)
        records = [row for name, row in view.records.items() if name.startswith(f"Stage {stage} ·")]
        published = stage == 1 and (view.output / "stage1-published-receipt.json").is_file()
        if published or stage < current or (stage == current and state["state"] == "complete"):
            label = "Complete"
        elif stage == current and state["state"] in ("running", "failed"):
            label = "In progress" if state["state"] == "running" else "Failed"
        else:
            label = "Checkpoint" if records else aggregate_rows(children).state
        seconds = sum(record["seconds"] for record in records) if records else None
        if stage == 1 and label == "Complete" and records:
            next_starts = [record["started"] for name, record in view.records.items() if name.startswith("Stage 2 ·")]
            if next_starts:
                seconds = max(seconds, (min(next_starts) - min(r["started"] for r in records)).total_seconds())
        return TaskRow(label, seconds=seconds)
    if children:
        return aggregate_rows(children)
    if key == "stage2-gate":
        result = decisions.get("stage2")
        label = {"complete": "Complete", "analysis_required": "Waiting", "incomplete": "Stopped",
                 "blocked_missing_verified_audio": "Blocked"}.get(result, "Upcoming")
        return TaskRow(label, note=decisions.get("reason") or
                       ("Stage 2 results are ready for review." if result == "analysis_required" else ""))
    if key == "stage3-summary":
        return TaskRow({"complete": "Complete", "skipped": "Skipped", "running": "In progress"}.get(
            decisions.get("stage3"), "Upcoming"))
    if key.startswith("stage3-") and decisions.get("stage2") in ("analysis_required", "complete", "incomplete"):
        if key.removeprefix("stage3-") not in decisions.get("completed_configurations", []):
            return TaskRow("Skipped")

    match = node.get("phase")
    records = [row for name, row in view.records.items() if match and match in name]
    artifact = node.get("artifact")
    saved = bool(artifact and (view.output / artifact).exists())
    resolved = saved or bool(decisions.get(node.get("decision")))
    elapsed = sum(row["seconds"] for row in records) if records else None
    if match and match in phase:
        return TaskRow("In progress", progress_text(state["completed"], state["total"]), elapsed)
    if resolved or any(row["complete"] for row in records):
        return TaskRow("Complete", seconds=elapsed)
    return TaskRow("Checkpoint" if records else "Upcoming", seconds=elapsed)


def project_tree(entries, views, setup):
    rows, children = {}, {}
    small_tasks = [setup.get(("small", task), TaskRow()) for task in ("cpu-cache", "xpu-slot", "qualification")]
    failed = next((row for row in small_tasks if row.state in ("Blocked", "Failed")), None)
    for iid, parent, family, node in reversed(entries):
        view = views[family]
        if "task" in node:
            row = setup.get((family, node["task"]), TaskRow())
        elif "round" in node:
            target = node["round"]
            ready = validated_count(view.output, target)
            if ready == len(ADAPTERS):
                label = "Complete"
            elif view.decisions.get("stage2_round_target") == target:
                label = {"running": "In progress", "incomplete": "Stopped"}.get(
                    view.decisions.get("stage2"), "Checkpoint")
            else:
                label = "Checkpoint" if ready else "Upcoming"
            row = TaskRow(label, progress_text(ready, len(ADAPTERS), "validated"),
                          note=(view.decisions.get("reason") or "") if label == "Stopped" else "")
        elif "checkpoint" in node:
            row = checkpoint_task(view, *node["checkpoint"])
        else:
            row = existing_task(node, view, children.get(iid, []))
        if family == "small" and failed and "task" not in node and row.state in ("Upcoming", "Checkpoint"):
            row = row._replace(state="Blocked", note=failed.note)
        if node["id"] == family and view.elapsed:
            row = row._replace(note="\n".join(filter(None, (row.note, view.elapsed))))
        rows[iid] = row
        children.setdefault(parent, []).append(row)
    return rows


def family_activity(view, setup, family):
    state = view.state
    if state.get("updated_at"):
        clock = datetime.fromisoformat(state["updated_at"]).astimezone().strftime("%H:%M:%S")
        phase = display_text(state["phase"], view.names).removeprefix(f"Stage {state['stage_index']} · ")
        progress = progress_text(state["completed"], state["total"])
        details = f"{phase} · {progress} · {state['state'].replace('_', ' ')} · updated {clock}"
        error = state["state"] in ("failed", "blocked", "incomplete")
        note = state.get("message") if error or state["state"] == "waiting" else round_progress_text(
            view.output, view.decisions)
        return "\n".join(part for part in (details, note) if part), error

    phases = (("recovery", "Vital recovery"), ("cpu-cache", "SAME-S CPU cache"), ("xpu-slot", "XPU access"),
              ("qualification", "XPU qualification"))
    for states in (("Failed",), ("In progress", "Waiting"), ("Blocked",)):
        for key, title in phases:
            row = setup.get((family, key), TaskRow())
            if row.state in states:
                headline = " · ".join(part for part in (title, row.state, row.progress) if part)
                if row.seconds is not None:
                    headline += f" · {format_elapsed(row.seconds)}"
                return "\n".join(part for part in (headline, row.note) if part), row.state in ("Failed", "Blocked")
    return "Waiting for worker status", False


def series_style(family, mode):
    colors = {("medium", "latent"): "#004C99", ("medium", "generator"): "#A63A00",
              ("small", "latent"): "#006B3C", ("small", "generator"): "#9B2168"}
    return colors[(family, mode.split("-", 1)[0])], mode.endswith("transformer")


def main(output, *, small=False, small_study=None, small_recovery=None):
    set_dpi_awareness()
    root = tk.Tk()
    combined = small_study is not None
    initial_family = "small" if small else "medium"
    run_paths = {initial_family: output}
    if combined:
        run_paths["small"] = small_study / "formal"
    names = {"medium": CONFIGURATION_NAMES, "small": SMALL_CONFIGURATION_NAMES}
    suffix = " · Medium and Small" if combined else " · Small Music" if small else ""
    root.title("OBRUXO · Issue 187 Vital surrogates" + suffix)
    window_width, window_height = int(root.winfo_screenwidth() * .94), int(root.winfo_screenheight() * .86)
    panel_width = int(window_width * .48)
    root.geometry(f"{window_width}x{window_height}+0+0")
    root.minsize(1040, 780)
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    body = tkfont.Font(root, family="Segoe UI", size=10)
    heading = tkfont.Font(root, family="Segoe UI", size=10, weight="bold")
    legend_font = tkfont.Font(root, family="Segoe UI", size=9)
    curve_width = max(3, round(body.metrics("linespace") / 8))
    point_radius = curve_width + 2
    dash_pattern = (3 * curve_width, 2 * curve_width)
    style = ttk.Style(root)
    style.configure("Treeview", font=body, rowheight=body.metrics("linespace") + 10)
    style.configure("Treeview.Heading", font=heading)
    style.configure("TLabel", font=body)
    split = tk.PanedWindow(root, orient=tk.HORIZONTAL, sashwidth=14, sashpad=3, sashrelief="raised",
                           sashcursor="sb_h_double_arrow", showhandle=True, handlesize=16, handlepad=4,
                           opaqueresize=True, borderwidth=0, relief="flat", background="#b5b5b5")
    split.grid(row=0, column=0, sticky="nsew")

    side = ttk.Frame(split, padding=10, width=panel_width)
    side.rowconfigure(1, weight=1)
    side.columnconfigure(0, weight=1)
    ttk.Label(side, text="Study plan", font=heading).grid(row=0, column=0, sticky="w", pady=(0, 6))
    tree = ttk.Treeview(side, columns=("state", "progress", "elapsed"), show="tree headings", selectmode="browse")
    for column, title, fraction, minimum, anchor in (
        ("#0", "Task / subtask", .49, 195, "w"), ("state", "State", .15, 86, "w"),
        ("progress", "Progress", .21, 108, "w"), ("elapsed", "Elapsed", .15, 92, "e"),
    ):
        tree.heading(column, text=title, anchor=anchor)
        tree.column(column, width=int((panel_width - 56) * fraction), minwidth=minimum, anchor=anchor, stretch=True)
    palette = {
        "complete": ("#e8f5e9", "#1b5e20"), "active": ("#e3f2fd", "#0d47a1"),
        "checkpoint": ("#fff8e1", "#795000"), "failed": ("#ffebee", "#b71c1c"),
        "waiting": ("#f1f3f7", "#37415a"), "upcoming": ("#ffffff", "#444444"),
    }
    for tag, (background, foreground) in palette.items():
        tree.tag_configure(tag, background=background, foreground=foreground)
    tags = {"Complete": "complete", "In progress": "active", "Training": "active", "Validating": "active",
            "Checkpoint": "checkpoint", "Failed": "failed", "Stopped": "failed", "Blocked": "failed",
            "Waiting": "waiting", "Skipped": "waiting", "Not run": "waiting"}
    scrollbar = ttk.Scrollbar(side, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    tree.grid(row=1, column=0, sticky="nsew")
    scrollbar.grid(row=1, column=1, sticky="ns", padx=(6, 13))
    note = ttk.Label(side, justify="left")
    note.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
    side.bind("<Configure>", lambda event: note.config(wraplength=max(180, event.width - 28)))
    specs = combined_plan_tree() if combined else plan_tree(names[initial_family])
    entries = list(walk_tree(specs, initial_family))
    for iid, parent, _, node in entries:
        expanded = node["id"] in ("stage2", "medium", "small", "rounds") and not iid.startswith("stage3")
        tree.insert(parent, "end", iid=iid, text=node["title"], open=expanded, values=("Upcoming", "", "—"))
    displayed_rows = {}

    def show_task_note(_event=None):
        selected = tree.selection()
        row = displayed_rows.get(selected[0]) if selected else None
        note.config(text=row.note if row and row.note else "Select a task for details. Drag the divider or column edges to resize.")

    tree.bind("<<TreeviewSelect>>", show_task_note)
    show_task_note()

    dashboard = ttk.Frame(split, padding=12, width=window_width - panel_width)
    dashboard.columnconfigure(0, weight=1)
    dashboard.rowconfigure(3, weight=1)
    split.add(side, minsize=min(550, panel_width), stretch="always", padx=3, pady=3)
    split.add(dashboard, minsize=480, stretch="always", padx=3, pady=3)
    activities = ttk.Frame(dashboard)
    activities.grid(row=0, column=0, sticky="ew")
    activities.columnconfigure(0, weight=1)
    cards = {}
    for index, family in enumerate(run_paths):
        card = ttk.LabelFrame(activities, text=FAMILY_NAMES[family], padding=(8, 3))
        card.grid(row=index, column=0, sticky="ew", pady=(0, 4))
        label = ttk.Label(card, text="Waiting for worker status", justify="left")
        label.pack(anchor="w", fill="x")
        card.bind("<Configure>", lambda event, widget=label: widget.config(wraplength=max(160, event.width - 24)))
        cards[family] = label

    filters = ttk.Frame(dashboard)
    filters.grid(row=1, column=0, sticky="w", pady=(2, 4))
    metric_var = tk.StringVar(root, value=VALIDATION_METRICS["mel_log1p"])
    family_var = tk.StringVar(root, value="All families")
    path_var = tk.StringVar(root, value="All paths")
    training_var = tk.StringVar(root, value="Decoder")
    curve_range = tk.StringVar(root, value="full")
    metric_by_label = {label: key for key, label in VALIDATION_METRICS.items()}
    legend = tk.Canvas(dashboard, height=20, background="#f0f0f0", highlightthickness=0)
    legend.grid(row=2, column=0, sticky="ew")
    canvas = tk.Canvas(dashboard, height=420, background="white", highlightthickness=1, highlightbackground="#b5b5b5")
    canvas.grid(row=3, column=0, sticky="nsew")
    chart_status = ttk.Frame(dashboard)
    chart_status.grid(row=4, column=0, sticky="ew", pady=(4, 0))
    chart_status.columnconfigure(1, weight=1)
    hover = ttk.Label(chart_status, text="Hover for value", justify="left")
    hover.grid(row=0, column=1, sticky="w")
    events = ttk.Label(dashboard, justify="left")
    events.grid(row=5, column=0, sticky="w", pady=(2, 0))
    events.grid_remove()

    def wrap_dashboard(event):
        events.config(wraplength=max(160, event.width - 24))
        row, column = (1, 1) if event.width >= 620 else (2, 0)
        if path_controls.grid_info().get("row") != row:
            path_controls.grid(row=row, column=column, sticky="w", pady=(0, 3))

    dashboard.bind("<Configure>", wrap_dashboard)
    controls = ttk.Frame(dashboard)
    controls.grid(row=6, column=0, sticky="w", pady=(6, 0))
    paused = False
    curve_data = {family: {} for family in run_paths}
    compact_training = False

    def draw_marker(surface, x, y, color, transformer, radius):
        if transformer:
            return surface.create_polygon(x, y - radius, x + radius, y, x, y + radius, x - radius, y,
                                          fill=color, outline="white")
        return surface.create_oval(x - radius, y - radius, x + radius, y + radius,
                                   fill=color, outline="white")

    def draw_legend(series):
        legend.delete("all")
        width = max(160, legend.winfo_width())
        groups = {}
        for key, values in series.items():
            family, mode = key
            model = names[family][mode].split(" + ", 1)[1]
            groups.setdefault(model, []).append((key, bool(values)))
        cols = 2 if width >= 650 else 1
        slot = width / cols
        line = legend_font.metrics("linespace")
        key = legend.create_text(8, 2, text="Circle / solid: Residual MLP  ·  Diamond / dashed: Transformer  ·  Gray: no data",
                                 anchor="nw", font=legend_font, width=width - 16, fill="#555555")
        y = legend.bbox(key)[3] + 3
        items = list(groups.items())
        for start in range(0, len(items), cols):
            bottom = y + line
            for index, (model, variants) in enumerate(items[start:start + cols]):
                x = index * slot + 8
                mark_y = y + line / 2
                for j, (key, has_data) in enumerate(variants):
                    color, transformer = series_style(*key)
                    color = color if has_data else "#8b8b8b"
                    mark = x + j * 43
                    legend.create_line(mark, mark_y, mark + 35, mark_y, fill=color,
                                       width=curve_width, dash=dash_pattern if transformer else ())
                    draw_marker(legend, mark + 17.5, mark_y, color, transformer, point_radius - 1)
                has_any_data = any(ok for _, ok in variants)
                label = model if has_any_data else f"{model} · no data"
                label_color = series_style(*variants[0][0])[0] if has_any_data else "#555555"
                item = legend.create_text(x + 87, y, text=label, anchor="nw", font=legend_font,
                                          fill=label_color, width=int(slot - 99))
                bottom = max(bottom, legend.bbox(item)[3])
            y = bottom + 4
        height = max(20, y)
        if int(legend.cget("height")) != height:
            legend.config(height=height)

    def draw_plot(title, series, y, height):
        width = max(200, canvas.winfo_width())
        canvas.create_text(12, y + 3, text=title, anchor="nw", font=heading)
        coordinates = [xy for values in series.values() for xy in values]
        if not coordinates:
            canvas.create_text(12, y + height / 2, text="Waiting for metric data", anchor="w", fill="#616161", font=body)
            return
        x_max = max(1, max(step for step, _ in coordinates))
        if curve_range.get() == "detail":
            first = min(step for step, _ in coordinates)
            series = {key: [(step, value) for step, value in values if step > first]
                      for key, values in series.items()}
            coordinates = [xy for values in series.values() for xy in values]
            if not coordinates:
                canvas.create_text(12, y + height / 2, text="Waiting for later points", anchor="w",
                                   fill="#616161", font=body)
                return
        low, high = min(v for _, v in coordinates), max(v for _, v in coordinates)
        pad = max((high - low) * .10, abs(high) * .015, 1e-8)
        low, high = low - pad, high + pad
        ticks = (0., .25, .5, .75, 1.)
        y_labels = [f"{low + fraction * (high - low):.4g}" for fraction in ticks]
        left = max(36, max(map(body.measure, y_labels)) + 15)
        right = width - body.measure(f"{x_max:,}") / 2 - 12
        line = body.metrics("linespace")
        top, bottom = y + heading.metrics("linespace") + line / 2 + 11, y + height - 2 * line - 10
        if bottom - top < line * 1.2:
            canvas.create_text(12, y + height / 2, text="Enlarge the window to see the curves", anchor="w", font=body)
            return
        x_ticks = ticks if right - left >= 5 * body.measure(f"{x_max:,}") else (0., .5, 1.)
        for fraction, label in zip(ticks, y_labels, strict=True):
            if bottom - top < 2.8 * line and fraction not in (0., 1.):
                continue
            if bottom - top < 4.5 * line and fraction in (.25, .75):
                continue
            gy = bottom - fraction * (bottom - top)
            canvas.create_line(left, gy, right, gy, fill="#e1e1e1")
            canvas.create_text(left - 6, gy, text=label, anchor="e", fill="#555555", font=body)
        canvas.create_line(left, top, left, bottom, fill="#777777")
        canvas.create_line(left, bottom, right, bottom, fill="#777777")
        for fraction in x_ticks:
            x = left + fraction * (right - left)
            canvas.create_line(x, bottom, x, bottom + 4, fill="#777777")
            canvas.create_text(x, bottom + 6, text=f"{fraction * x_max:,.0f}", anchor="n", font=body)
        canvas.create_text((left + right) / 2, bottom + line + 7, text="Updates", anchor="n", font=body)
        markers = []
        for key, values in series.items():
            color, transformer = series_style(*key)
            dots = [(left + step / x_max * (right - left), bottom - (value - low) / (high - low) * (bottom - top))
                    for step, value in values]
            if len(dots) > 1:
                canvas.create_line(*[coordinate for dot in dots for coordinate in dot], fill=color,
                                   width=curve_width, dash=dash_pattern if transformer else ())
            markers.extend((key, point, value, color, transformer) for point, value in zip(dots, values, strict=True))
        for (family, mode), (x, py), (step, value), color, transformer in markers:
            dot = draw_marker(canvas, x, py, color, transformer, point_radius)
            label = f"{names[family][mode]} · {step:,} updates · {value:.6g}"
            canvas.tag_bind(dot, "<Enter>", lambda _e, info=label: hover.config(text=info))
            canvas.tag_bind(dot, "<Leave>", lambda _e: hover.config(text="Hover for value"))

    def redraw_curves(_event=None):
        canvas.delete("all")
        metric, family, path = metric_by_label[metric_var.get()], family_var.get(), path_var.get()
        training_path = training_var.get() if path == "All paths" else path
        training_filter.config(state="readonly" if path == "All paths" else "disabled")
        if path != "All paths":
            training_var.set(path)
        validation = selected_series(curve_data, metric, family, path)
        training = selected_series(curve_data, "training", family, training_path)
        draw_legend(validation)
        full_height = canvas.winfo_height()
        validation_title = f"Validation · {metric_var.get()}"
        training_title = f"Training objective · {training_path}"
        compact = full_height < body.metrics("linespace") * 10
        gutter = chart_switch.winfo_reqwidth() + 8 if compact else 0
        hover.config(wraplength=max(130, dashboard.winfo_width() - 24 - gutter))
        if compact:
            chart_switch.grid()
            chart_switch.config(text="Show validation" if compact_training else "Show training")
            title, series = (training_title, training) if compact_training else (validation_title, validation)
            draw_plot(title, series, 0, full_height)
        else:
            chart_switch.grid_remove()
            height = full_height // 2
            draw_plot(validation_title, validation, 0, height)
            draw_plot(training_title, training, height, height)

    def switch_chart():
        nonlocal compact_training
        compact_training = not compact_training
        redraw_curves()

    chart_switch = ttk.Button(chart_status, text="Show training", command=switch_chart)
    chart_switch.grid(row=0, column=0, padx=(0, 8))

    def choice(parent, title, variable, options, width):
        ttk.Label(parent, text=title).pack(side="left", padx=(0, 4))
        control = ttk.Combobox(parent, textvariable=variable, values=options, width=width, state="readonly")
        control.pack(side="left", padx=(0, 10))
        control.bind("<<ComboboxSelected>>", redraw_curves)
        return control

    filter_rows = [ttk.Frame(filters) for _ in range(4)]
    for index, frame in zip((0, 1, 3, 4), filter_rows, strict=True):
        frame.grid(row=index, column=0, sticky="w", pady=(0, 3))
    path_controls = ttk.Frame(filters)
    path_controls.grid(row=1, column=1, sticky="w", pady=(0, 3))
    choice(filter_rows[0], "Validation metric", metric_var, list(metric_by_label), 19)
    choice(filter_rows[1], "Family", family_var, ["All families", *(FAMILY_NAMES[k] for k in run_paths)], 20)
    choice(path_controls, "Path", path_var, ("All paths", "Decoder", "Generator"), 10)
    training_filter = choice(filter_rows[2], "Training path", training_var, ("Decoder", "Generator"), 10)
    for label, value in (("Full range", "full"), ("After first update", "detail")):
        ttk.Radiobutton(filter_rows[3], text=label, value=value, variable=curve_range,
                        command=redraw_curves).pack(side="left", padx=(0, 6))
    canvas.bind("<Configure>", redraw_curves)
    legend.bind("<Configure>", redraw_curves)

    def refresh():
        nonlocal displayed_rows, curve_data
        if not paused:
            try:
                views = {family: read_run(path, names[family]) for family, path in run_paths.items()}
                setup = {}
                schedule = {}
                if combined:
                    schedule = read_document(small_study / "schedule.json")
                    if schedule.get("medium_released"):
                        for family, view in views.items():
                            if (view.state["state"] == "running"
                                and (schedule.get("family") != family or schedule.get("state") == "failed")):
                                views[family] = view._replace(state={**view.state, "state": "waiting",
                                                                    "message": schedule.get("message")})
                    medium_smoke = read_run(output.parent / "issue187-selected-smoke", names["medium"])
                    qualified = medium_smoke.decisions.get("qualified_configurations", [])
                    row = run_task(medium_smoke, "", completed=set(qualified) == set(ADAPTERS))
                    setup["medium", "medium-qualification"] = row._replace(
                        progress=progress_text(len(qualified), len(ADAPTERS), "qualified"))
                    setup.update({("small", key): row for key, row in
                                  small_preparation(small_study, small_recovery, datetime.now(timezone.utc)).items()})
                first_refresh = not displayed_rows
                displayed_rows = project_tree(entries, views, setup)
                if schedule.get("message"):
                    stage2 = displayed_rows["stage2"]
                    displayed_rows["stage2"] = stage2._replace(
                        state="Stopped" if schedule["state"] == "failed" else stage2.state,
                        note=schedule["message"])
                for iid, row in displayed_rows.items():
                    tree.item(iid, values=(row.state, row.progress, format_elapsed(row.seconds)),
                              tags=(tags.get(row.state, "upcoming"),))
                    if first_refresh and iid.endswith("-arm") and row.state == "In progress":
                        tree.item(iid, open=True)
                show_task_note()
                recent = []
                for family, view in views.items():
                    text, is_error = family_activity(view, setup, family)
                    cards[family].config(text=text, foreground="#a12424" if is_error else "#222222")
                    if view.elapsed:
                        recent.append(f"{FAMILY_NAMES[family]} · {view.elapsed}")
                    lines = tail_lines(view.output / "events.log", count=1 if combined else 2)
                    if view.state.get("updated_at") and lines:
                        recent.extend(recent_event_text(view.state, lines).splitlines()[1:])
                events.config(text="\n".join(recent))
                curves = {family: read_curve_data(view.output, view.reports) for family, view in views.items()}
                if curves != curve_data:
                    curve_data = curves
                    redraw_curves()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                events.config(text=f"Waiting for a readable status update · {exc}")
        root.after(2500, refresh)

    def toggle():
        nonlocal paused
        paused = not paused
        play.config(text="Play monitor" if paused else "Pause monitor")

    play = ttk.Button(controls, text="Pause monitor", command=toggle)
    play.pack(side="left")
    ttk.Button(controls, text="Stop monitor", command=root.destroy).pack(side="left", padx=6)
    ttk.Label(controls, text="Monitor only").pack(side="left", padx=(0, 8))
    show_events = tk.BooleanVar(root)
    ttk.Checkbutton(controls, text="Show timing and events", variable=show_events,
                    command=lambda: events.grid() if show_events.get() else events.grid_remove()).pack(side="left")
    refresh()
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--small", action="store_true", help="display only the separate SAME-S and Small Music run")
    parser.add_argument("--small-study", type=Path, help="also include this Small experiment workspace")
    parser.add_argument("--small-recovery", type=Path, help="receipt-checked waveform recovery for the Small study")
    args = parser.parse_args()
    if bool(args.small_study) != bool(args.small_recovery) or (args.small and args.small_study):
        parser.error("combined view requires both --small-study and --small-recovery, without --small")
    main(args.output, small=args.small, small_study=args.small_study, small_recovery=args.small_recovery)
