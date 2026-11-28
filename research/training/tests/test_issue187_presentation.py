import ast
from datetime import datetime, timezone
import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "reports/scripts/show_issue187_progress.py"
SPEC = importlib.util.spec_from_file_location("show_issue187_progress", SCRIPT)
MONITOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MONITOR)
RUNNER = SCRIPT.with_name("issue187_surrogate_adapters.py")
CLI = SCRIPT.with_name("run_issue187_surrogates.py")


def test_stage2_configurations_use_adapter_then_frozen_model_names():
    expected = {
        "latent-residual_mlp": "Residual MLP + SAME-L",
        "latent-transformer": "Transformer + SAME-L",
        "generator-residual_mlp": "Residual MLP + Stable Audio 3 Medium",
        "generator-transformer": "Transformer + Stable Audio 3 Medium",
    }
    assert MONITOR.CONFIGURATION_NAMES == expected

    def nodes(tree):
        for node in tree:
            yield node
            yield from nodes(node.get("children", []))

    tree = list(nodes(MONITOR.plan_tree()))
    assert [node["title"] for node in tree if node["id"].endswith("-arm")] == list(expected.values())
    assert MONITOR.display_text("Stage 2 · latent-transformer updates") == (
        "Stage 2 · Transformer + SAME-L updates")
    mlp = next(node for node in tree if node["id"] == "latent-residual_mlp-arm")
    subtasks = {node["id"]: node for node in mlp["children"]}
    assert subtasks["latent-residual_mlp-load"]["artifact"] == "arm-latent-residual_mlp.json"
    assert subtasks["latent-residual_mlp-checkpoint-0"]["title"] == "Baseline validation · 0 updates"
    checkpoints = [node["checkpoint"] for node in mlp["children"] if "checkpoint" in node]
    assert checkpoints == [("latent-residual_mlp", step) for step in MONITOR.MILESTONES]
    assert len(subtasks) == len(checkpoints) + 1


def test_monitor_combines_resumed_training_and_validation_for_one_checkpoint(tmp_path):
    mode = "generator-transformer"
    phase = "Stage 2 · Transformer + Stable Audio 3 Medium"
    (tmp_path / "events.log").write_text(
        f"2026-11-28T09:00:00+00:00 {phase} updates: 0/6000 (running)\n"
        f"2026-11-28T09:12:00+00:00 {phase} updates: 700/6000 (running)\n"
        "2026-11-28T10:00:00+00:00 Stage 1 · Verify input receipts: 0/1 (running)\n"
        f"2026-11-28T10:01:00+00:00 {phase} updates: 0/1500 (running)\n"
        f"2026-11-28T10:22:00+00:00 {phase} updates: 1000/1500 (running)\n"
        f"2026-11-28T10:22:00+00:00 {phase} validation at 1,000: 0/256 (running)\n"
        f"2026-11-28T10:37:00+00:00 {phase} validation at 1,000: 256/256 (running)\n",
        encoding="utf-8",
    )

    def row(clock, activity, completed, total):
        timestamp = datetime.fromisoformat(f"2026-11-28T{clock}+00:00")
        state = {"phase": f"{phase} {activity}", "completed": completed, "total": total, "state": "running"}
        records, _, update_times = MONITOR.read_timeline(tmp_path, timestamp, state)
        return MONITOR.checkpoint_row(tmp_path, mode, 1_000, {"updates": 700}, state, records, update_times)

    assert row("10:11:00", "updates", 841, 1_500) == ("Training", 22 * 60)
    assert row("10:27:00", "validation at 1,000", 90, 256) == ("Validating", 38 * 60)
    (tmp_path / f"validation-{mode}-1000.json").touch()
    assert row("10:37:00", "validation at 1,000", 256, 256) == ("Validating", 48 * 60)
    (tmp_path / f"adapter-{mode}-1000.pt").touch()
    assert row("10:37:00", "validation at 1,000", 256, 256) == ("Complete", 48 * 60)


def test_monitor_flags_the_unfinished_checkpoint_of_a_stopped_arm(tmp_path):
    report = {"updates": 5_483, "stopped": "the arm reached its five-hour cap during an update"}
    state = {"phase": "Stage 2 · Transformer + Stable Audio 3 Medium updates", "state": "incomplete",
             "completed": 5_483}
    row = MONITOR.checkpoint_row(tmp_path, "generator-transformer", 5_500, report, state, {}, {})
    assert row == ("Stopped", None)


def test_monitor_keeps_elapsed_history_from_before_a_worker_restart(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "events.log").write_text(
        "2026-11-28T09:00:00+00:00 Stage 2 · arm updates: 0/100 (running)\n"
        "2026-11-28T09:00:12+00:00 Stage 2 · arm updates: 100/100 (complete)\n"
        "2026-11-28T08:00:00+00:00 Stage 1 · Verify input receipts: 0/1 (running)\n"
        "2026-11-28T08:30:00+00:00 Stage 1 · Verify input receipts: 1/1 (running)\n"
        "2026-11-28T09:10:00+00:00 Stage 1 · Verify input receipts: 0/1 (running)\n"
        "2026-11-28T09:10:01+00:00 Stage 1 · Verify input receipts: 1/1 (running)\n",
        encoding="utf-8",
    )
    records, _, _ = MONITOR.read_timeline(output, datetime(2026, 11, 28, 9, 11, tzinfo=timezone.utc))
    assert records["Stage 2 · arm updates"]["seconds"] == 12
    assert records["Stage 1 · Verify input receipts"]["seconds"] == 1


def test_monitor_reports_matched_round_progress(tmp_path):
    decisions = {"stage2_round_target": 1_500, "stage2_round_targets": [1_500, 3_000, 4_500, 6_000],
                 "stage2_round_configurations": list(MONITOR.CONFIGURATION_NAMES)}
    for name in ("generator-residual_mlp", "latent-residual_mlp"):
        (tmp_path / f"adapter-{name}-1500.pt").touch()
        (tmp_path / f"validation-{name}-1500.json").touch()
    (tmp_path / "validation-generator-transformer-1500.json").touch()
    assert MONITOR.round_progress_text(tmp_path, decisions) == (
        "Round 1 of 4 · 1,500 updates · 2/4 configurations validated")


def test_small_monitor_uses_same_s_and_small_music_names(tmp_path):
    names = MONITOR.SMALL_CONFIGURATION_NAMES
    stage2 = MONITOR.plan_tree(names)[1]["children"]
    assert [node["title"] for node in stage2 if node["id"].endswith("-arm")] == [
        "Residual MLP + SAME-S", "Transformer + SAME-S",
        "Residual MLP + Stable Audio 3 Small Music", "Transformer + Stable Audio 3 Small Music",
    ]
    mode = "generator-transformer"
    phase = f"Stage 2 · {names[mode]} updates"
    (tmp_path / "events.log").write_text(f"2026-11-28T09:00:00+00:00 {phase}: 0/1500 (running)\n",
                                        encoding="utf-8")
    state = {"phase": phase, "completed": 92, "total": 1_500, "state": "running"}
    records, _, timings = MONITOR.read_timeline(tmp_path, datetime(2026, 11, 28, 9, 2, tzinfo=timezone.utc),
                                                state, names)
    assert MONITOR.checkpoint_row(tmp_path, mode, 500, {}, state, records, timings, names) == ("Training", 120)


def test_monitor_current_run_time_includes_inline_validation_without_pilot_time(tmp_path):
    (tmp_path / "events.log").write_text(
        "2026-11-28T09:00:00+00:00 Stage 2 · arm updates: 0/500 (running)\n"
        "2026-11-28T09:15:00+00:00 Stage 2 · arm updates: 500/500 (running)\n"
        "2026-11-28T10:00:00+00:00 Stage 1 · Verify input receipts: 0/1 (running)\n"
        "2026-11-28T10:00:30+00:00 Stage 1 · Verify input receipts: 1/1 (running)\n"
        "2026-11-28T10:01:00+00:00 Stage 2 · arm updates: 0/6000 (running)\n"
        "2026-11-28T11:23:00+00:00 Stage 2 · arm validation at 1,000: 0/256 (running)\n"
        "2026-11-28T11:38:00+00:00 Stage 2 · arm validation at 1,000: 256/256 (running)\n"
        "2026-11-28T11:38:00+00:00 Stage 2 · arm updates: 0/6000 (running)\n",
        encoding="utf-8",
    )
    records, elapsed, _ = MONITOR.read_timeline(tmp_path, datetime(2026, 11, 28, 11, 48, tzinfo=timezone.utc))
    assert records["Stage 2 · arm updates"]["seconds"] == 107 * 60
    assert "1h 48m 00s elapsed" in elapsed
    assert "Optimizer updates 1h 32m 00s · Validation 15m 00s · Other 1m 00s" in elapsed


def test_monitor_hides_curve_points_above_the_current_update_budget(tmp_path):
    (tmp_path / "arm-latent-residual_mlp.json").write_text(
        '{"logs":[{"update":6000,"loss":0.2},{"update":6500,"loss":0.1}]}', encoding="utf-8")
    for step, value in ((6000, 0.2), (8000, 0.1)):
        (tmp_path / f"validation-latent-residual_mlp-{step}.json").write_text(
            f'{{"metrics":{{"mel_log1p":{value},"spectral_loss":{value}}}}}', encoding="utf-8")
    curves = MONITOR.read_learning_curves(tmp_path)
    assert curves["training"]["latent-residual_mlp"] == [(6000, 0.2)]
    assert curves["validation"]["latent-residual_mlp"] == [(6000, 0.2)]


def test_monitor_recent_events_include_live_status_and_localize_log_times():
    state = {"updated_at": "2026-11-28T16:28:02+00:00", "phase": "Stage 2 · generator-residual_mlp updates",
             "completed": 2_137, "total": 6_000, "state": "running"}
    text = MONITOR.recent_event_text(
        state, ["2026-11-28T16:24:49+00:00 Stage 2 · generator-residual_mlp updates: 2100/6000 (running)"])
    assert "2,137/6,000 (running)" in text
    assert "Residual MLP + Stable Audio 3 Medium" in text
    assert "+00:00" not in text


def test_formal_stage2_runs_to_its_update_budget_without_wall_clock_cutoff():
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    def names(target):
        if isinstance(target, ast.Name):
            yield target.id
        elif isinstance(target, (ast.Tuple, ast.List)):
            for child in target.elts:
                yield from names(child)

    cap = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
               and "CAP_SECONDS" in {name for target in node.targets for name in names(target)})
    assert isinstance(cap, ast.Tuple) and isinstance(cap.elts[0], ast.Attribute) and cap.elts[0].attr == "inf"
    maximum = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and "MAX_UPDATES" in {name for target in node.targets for name in names(target)})
    assert isinstance(maximum, ast.Tuple) and maximum.elts[1].value == 6_000
    cli = ast.parse(CLI.read_text(encoding="utf-8"))
    target_argument = next(node for node in ast.walk(cli) if isinstance(node, ast.Call)
                           and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
                           and node.args and isinstance(node.args[0], ast.Constant)
                           and node.args[0].value == "--target-step")
    choices = next(keyword.value for keyword in target_argument.keywords if keyword.arg == "choices")
    assert tuple(value.value for value in choices.elts) == (500, 6000)


def test_stage2_finishes_stable_audio_3_medium_arms_before_same_l():
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    modes = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "available" for target in node.targets))
    assert isinstance(modes, ast.IfExp)
    assert tuple(element.value for element in modes.body.elts) == ("generator", "latent")
    assert MONITOR.MILESTONES[-1] == 6_000
    assert MONITOR.plan_tree()[1]["children"][2]["children"][-1]["title"] == "Train to 6,000 updates and validate"


def test_report_defines_embedded_decoder_and_medium_trunk_once():
    report = SCRIPT.parents[1] / "issue187_pretrained_vital_surrogates" / "STAGE2_PREPARATION.md"
    content = report.read_text(encoding="utf-8")
    assert content.count("SAME-L names the embedded autoencoder's decoder") == 1
    assert content.count("Stable Audio 3 Medium names the frozen DiT together with that same decoder") == 1
    for name in MONITOR.CONFIGURATION_NAMES.values():
        assert f"| {name} |" in content
