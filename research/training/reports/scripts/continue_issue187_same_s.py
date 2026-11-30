"""Resume both SAME-S adapters in matched, stoppable 500-update rounds."""

import argparse
from pathlib import Path
import shutil
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

import issue187_surrogate_adapters as adapters
import run_issue187_architecture as architecture
import run_issue187_stage3 as stage3


BASE, EX = architecture.BASE, architecture.EX
INITIAL, TARGET, BLOCK = 6000, 12000, 500
SPECS = {name: spec for name, spec in architecture.SPECS.items() if spec[0] == "same-s"}
STOP_REQUEST = "stop-after-round.request"


class RoundProgress(EX.Progress):
    def __init__(self, output):
        super().__init__(output)
        self.round_index = 1
        self.stage_count = (TARGET - INITIAL) // BLOCK + 1

    def set(self, phase, total, _index):
        super().set(phase, total, self.round_index)


def check_inputs(args, progress):
    receipt_path = args.same_s_formal / "input-receipts.json"

    def receipt_progress(*, completed=0, total=None, **_):
        if total is not None:
            progress.total = total
        progress.update(completed)

    progress.set("Verify cached training and validation pairs", 1, 1)
    _, _, training, validation, receipts = BASE.load_sources(
        BASE.TRAINING_SOURCE, EX.PROXY_SOURCE, args.output, SimpleNamespace(update=receipt_progress))
    if receipts != EX.read_json(receipt_path):
        raise ValueError("Continuation sources differ from the saved Stage 2 training receipts")
    latents = args.same_s_formal / "latents-same-s"
    expected = [latents / f"train-{row['source_stage']}-{row['pair_id']}.pt" for row in training]
    expected.extend(latents / f"validation-{row['pair_id']}.pt" for row in validation)
    if any(not path.is_file() for path in expected):
        raise ValueError("The saved latent cache is incomplete")
    progress.set("Verify saved native validation audio", 2 * len(validation), 1)
    ledger = EX.receipts(EX.PROXY_SOURCE)
    for index, row in enumerate(validation, 1):
        for role, _ in EX.ROLES:
            pair_id = row["pair_id"]
            wave = np.load(args.validation_audio / f"{pair_id}-{role}.npy", mmap_mode="r", allow_pickle=False)
            label = f"{pair_id}:{role}"
            EX.require_audio(wave, ledger[label], label)
        progress.update(2 * index)
    return training, validation, latents, BASE.sha256_file(receipt_path)


def run(args, progress):
    stop = args.output / STOP_REQUEST
    if args.resume:
        stop.unlink(missing_ok=True)
    training, validation, latents, input_hash = check_inputs(args, progress)
    progress.set("Load both frozen SAME-S checkpoints", len(SPECS), 1)
    codec = BASE.SurrogateCodec(BASE.PilotCodec(), expanded=True)
    pilot = EX.read_json(args.pilot / "manifest.json")
    models, fingerprints = architecture.load_adapters(args, codec, pilot, specs=SPECS, midi_source=args.same_s_formal)
    manifest = {"source_checkpoints": fingerprints, "input_receipts_sha256": input_hash, "initial_updates": INITIAL,
                "target_updates": TARGET, "round_updates": BLOCK, "validation_clips": 2 * len(validation),
                "device": pilot["mlp_same_s"]["device"], "torch": torch.__version__}
    path = args.output / "manifest.json"
    if path.exists() and EX.read_json(path) != manifest:
        raise ValueError("Output directory belongs to a different continuation")
    BASE.write_json(path, manifest)

    reports, named = {}, {}
    for index, (key, adapter) in enumerate(models.items(), 1):
        adapter.network.train().requires_grad_(True)
        name = adapter.name
        source = args.same_s_formal / f"adapter-{name}-{INITIAL}.pt"
        resume_path = args.output / f"adapter-{name}-latest.pt"
        if not resume_path.exists():
            shutil.copyfile(source, resume_path)
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        if (saved["codec_revision"] != fingerprints[key]["codec_revision"] or saved["update"] < INITIAL
                or saved["update"] > TARGET or not saved["optimizer"]["state"]):
            raise ValueError(f"Invalid continuation checkpoint for {name}")
        reports[name], named[name] = saved["report"], adapter
        progress.update(index)

    names = tuple(named)
    rounds = []
    last_matched = INITIAL
    for index, target in enumerate(range(INITIAL + BLOCK, TARGET + 1, BLOCK), 1):
        completed = all(adapters.round_checkpoint(args.output, name, reports[name], target) for name in names)
        if not completed and stop.exists():
            progress.set("Stopped after the matched checkpoint", 1, 1)
            progress.update(1, state="stopped", message=f"Both arms saved through {last_matched:,} updates")
            return
        progress.round_index = index + 1
        for name in names if index % 2 else names[::-1]:
            if adapters.round_checkpoint(args.output, name, reports[name], target):
                continue
            torch.manual_seed(adapters.SEED)
            report = adapters.arm(args.output, named[name], training, validation, codec, latents, args.validation_audio,
                                  {}, progress, perf_counter(), target_step=target, update_cap=TARGET)
            if report.get("stopped") or not adapters.round_checkpoint(args.output, name, report, target):
                raise RuntimeError(f"{name} did not finish the {target:,}-update round: {report.get('stopped')}")
            reports[name] = report
        adapters.write_round_report(args.output, target, names, reports, {}, "same-s")
        data = {name: adapters.round_checkpoint(args.output, name, reports[name], target) for name in names}
        rounds.append({"updates": target, "arms": {name: {k: record[k] for k in ("mel_log1p", "spectral_loss")}
                                                   for name, record in data.items()}})
        BASE.write_json(args.output / "round-results.json", rounds)
        last_matched = target
        progress.set("Matched training round complete", 1, 1)
        progress.update(1, log=True, message=f"Both arms at {target:,} · " + " · ".join(
            f"{named[name].label}: MEL {data[name]['mel_log1p']:.5f}" for name in names))
    progress.update(1, state="complete", message=f"Both arms saved and validated at {TARGET:,} updates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "same-s-formal", "midi-checkpoint", "validation-audio", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="clear an earlier stop request and continue from saved checkpoints")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    progress = RoundProgress(args.output)
    torch.set_num_threads(4)
    try:
        run(args, progress)
    except Exception as exc:
        progress.failures += 1
        progress.update(progress.done, state="failed", message=str(exc))
        raise


if __name__ == "__main__":
    main()
