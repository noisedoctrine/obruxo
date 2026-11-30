"""Confirm the Stage 3 shortlist on both performances of each unused patch root."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import run_issue187_architecture as architecture
import run_issue187_matched_inversion as matched
import run_issue187_stage3 as stage3
import run_surrogate_model_selection as inversion


BASE, EX, DIRECT = architecture.BASE, architecture.EX, architecture.DIRECT
SPECS = {name: spec for name, spec in architecture.SPECS.items() if spec[0] == "same-s"}
ARMS = (DIRECT, *SPECS)
TRANSFORMER = "transformer_same_s_latent"
ROOT_COUNT, CASE_COUNT = 34, 68
MEL_MARGIN = 0.0010
RUN_BUDGET_SECONDS = 40 * 60


def select_cases(held_out, reference):
    by_id = {case["case_id"]: case for case in held_out}
    used = {case["state_id"] for case in reference}
    if len(reference) != 64 or len(used) != 62 or any(by_id.get(case["case_id"]) != case for case in reference):
        raise ValueError("Expected the recorded 64-case Stage 3 reference panel")
    cases = sorted((case for case in held_out if case["state_id"] not in used), key=lambda case: case["case_id"])
    counts = Counter(case["state_id"] for case in cases)
    if len(cases) != CASE_COUNT or len(counts) != ROOT_COUNT or set(counts.values()) != {2}:
        raise ValueError("Expected both performances from every one of the 34 unused roots")
    return cases


def run(args, progress):
    began = perf_counter()
    progress.set("Freeze the decision rule and verify checkpoints", 2, 1)
    frozen = EX.read_json(stage3.BASELINE / "plan.json")
    policy = frozen["plan"]["evaluation"]["optimizer"]
    reference = EX.read_json(args.reference / "manifest.json")
    reference_status = EX.read_json(args.reference / "status.json")
    pilot = EX.read_json(args.pilot / "manifest.json")
    if (reference_status["state"] != "complete" or reference_status["completed"] != 64
            or reference["source_plan_sha256"] != frozen["id"] or frozen["id"] != BASE.canonical_sha256(frozen["plan"])
            or policy != reference["optimization_policy"] or policy != pilot["optimization_policy"]):
        raise ValueError("Expected the completed 64-case reference run and frozen optimizer policy")
    cases = select_cases(frozen["plan"]["evaluation"]["cases"], reference["cases"])
    codec = BASE.SurrogateCodec(BASE.PilotCodec(), expanded=True)
    if (policy["steps"] != 16 or policy["refined_category_count"] != 6 or policy["learning_rate"] != inversion.OPTIMIZER_LR
            or policy["normalized_radius"] != inversion.OPTIMIZER_RADIUS
            or policy["legal_category_shortlist"] != [list(choices) for choices in inversion.candidate_categories(codec)]):
        raise ValueError("Search no longer matches the recorded reference policy")
    if BASE.sha256_file(args.direct_checkpoint) != reference["checkpoints"][DIRECT]["checkpoint_sha256"]:
        raise ValueError("Direct MLP checkpoint differs from the reference")
    direct = matched.load_direct(args.direct_checkpoint, codec, frozen["id"])
    progress.update(1)
    loaded, checkpoints = architecture.load_adapters(args, codec, pilot, specs=SPECS, midi_source=args.reference)
    if any(record != reference["checkpoints"][name] for name, record in checkpoints.items()):
        raise ValueError("SAME-S checkpoint or codec differs from the reference")
    manifest = {"cases": cases, "arms": ARMS, "stage": "confirmation", "mel_margin": MEL_MARGIN,
                "source_plan_sha256": frozen["id"], "optimization_policy": policy,
                "reference_manifest_sha256": BASE.sha256_file(args.reference / "manifest.json"),
                "checkpoints": {DIRECT: reference["checkpoints"][DIRECT], **checkpoints},
                "renderer": reference["renderer"], "device": reference["device"], "torch": reference["torch"],
                "decision_rule": "Transformer minus direct: 95% paired MEL upper bound <= margin and no clear #185 penalty"}
    path = args.output / "manifest.json"
    if path.is_file():
        saved = EX.read_json(path)
        manifest["plan_recorded_at"] = saved["plan_recorded_at"]
        if BASE.canonical_sha256(saved) != BASE.canonical_sha256(manifest):
            raise ValueError("Output belongs to a different confirmation run")
    else:
        manifest["plan_recorded_at"] = datetime.now(timezone.utc).isoformat()
        BASE.write_json(path, manifest)
    progress.update(2)
    for name in ("audio", "cases"):
        (args.output / name).mkdir(exist_ok=True)
    ledger = EX.receipts(args.output) if (args.output / "renders.jsonl").is_file() else {}
    progress.set("Score the 68 new cases through Vital", len(cases), 2)
    rows = []
    with inversion.native_session(args.output, codec, 4) as renderer:
        for index, case in enumerate(cases):
            if perf_counter() - began >= RUN_BUDGET_SECONDS:
                progress.update(len(rows), state="blocked", message="Reached the 40-minute run allocation")
                break
            rows.append(architecture.run_case(case, index, None, args, renderer, ledger, manifest["renderer"],
                                              direct, loaded, codec, policy, arms=ARMS))
            progress.update(len(rows), log=True, message=case["case_id"])
    BASE.write_json(args.output / "cases.json", rows)
    if len(rows) == len(cases):
        progress.update(len(rows), state="complete", message=f"{len(rows)}/{len(cases)} three-way cases scored")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "pilot", "direct-checkpoint", "same-s-formal", "midi-checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    progress = inversion.Progress(args.output)
    progress.stage_count = 2
    try:
        run(args, progress)
    except Exception as exc:
        progress.failures += 1
        progress.update(progress.done, state="failed", message=str(exc))
        raise


if __name__ == "__main__":
    main()
