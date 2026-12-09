"""Run the supervised routing comparison and the matched native-audio follow-up."""

# ruff: noqa: E402
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import monotonic
import sys


RESEARCH = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(RESEARCH / name) for name in ("data_generation", "training", "modelling/frozen_encoder_retrieval")]

from obruxo_data.hashing import canonical_sha256
from obruxo_data.render.base import FULL_PRESET_RENDERER_ID
from obruxo_data.render.qa import audio_float32_sha256
from obruxo_training.audit import write_json
from obruxo_training.stream import NativeRendererFactory, RenderWorkerPool
from obruxo_training.surrogate_pilot import Progress
from scipy.io import wavfile

from issue193_routing_data import COUNTS, RATE, SEED, plan, render_request


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_once(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Frozen run definition differs from {path.name}")
    if not path.exists():
        write_json(path, value)


@contextmanager
def renderer(output, count):
    with (output / "renders.jsonl").open("a", encoding="utf-8") as ledger:
        worker = RenderWorkerPool(renderer_factory=NativeRendererFactory(renderer_id=FULL_PRESET_RENDERER_ID),
                                  worker_count=count, max_jobs=32)

        def render(jobs):
            requests = [render_request(patch, midi) for _, patch, midi in jobs]
            for (label, _, _), request in zip(jobs, requests, strict=True):
                ledger.write(json.dumps({"event": "attempt", "label": label, "request_id": request.request_id}) + "\n")
            ledger.flush()
            results = worker.render_many(requests, timeout=90.)
            for (label, _, _), request, (audio, receipt) in zip(jobs, requests, results, strict=True):
                record = {"event": "outcome", "label": label, "request_id": request.request_id, **receipt}
                ledger.write(json.dumps(record, allow_nan=False) + "\n")
                if audio is not None and (receipt["status"] != "accepted"
                        or receipt["provenance"]["request_id"] != request.request_id
                        or receipt["qa"]["audio_float32_sha256"] != audio_float32_sha256(audio)):
                    raise ValueError(f"Native receipt does not match {label}")
            ledger.flush()
            return results

        try:
            yield render
        finally:
            worker.close()


deadline = float('inf')


def guard(output):
    if monotonic() > deadline:
        raise TimeoutError('Issue 193 exceeded its worker deadline')
    if (output / "stop.request").exists():
        raise InterruptedError("Cooperative worker stop requested")


def audio_path(output, row, view):
    return output / "audio" / f"{row['id']}-{view}.wav"


def verified_audio(output, row, view):
    path = audio_path(output, row, view)
    receipt = read(path.with_suffix(".json"))
    rate, audio = wavfile.read(path)
    if (rate != RATE or receipt["status"] != "accepted" or audio.ndim != 2 or audio.shape[1] != 2
            or receipt["qa"]["audio_float32_sha256"] != audio_float32_sha256(audio)):
        raise ValueError(f"Saved training audio differs from its native receipt: {path.name}")
    return audio


def collect(output, rows, render, progress, chunk):
    (output / "audio").mkdir(exist_ok=True)
    jobs = [(row, view) for row in rows for view in range(2)]
    progress.set("Render source and transfer MIDI in Vital", len(jobs), 1)
    for offset in range(0, len(jobs), chunk):
        guard(output)
        batch = jobs[offset:offset + chunk]
        pending = [(row, view) for row, view in batch
                   if not audio_path(output, row, view).with_suffix(".json").exists()]
        for row, view in batch:
            if audio_path(output, row, view).with_suffix(".json").exists():
                verified_audio(output, row, view)
        results = render([(f"source/{row['id']}/{view}", row["patch"], row["midi"][view])
                          for row, view in pending]) if pending else []
        for (row, view), (audio, receipt) in zip(pending, results, strict=True):
            if audio is None:
                progress.failures += 1
                raise ValueError(f"Source fixture rejected for {row['id']} view {view}: {receipt.get('message', receipt)}")
            path = audio_path(output, row, view)
            wavfile.write(path, RATE, audio)
            write_json(path.with_suffix(".json"), receipt)
        progress.update(min(offset + len(batch), len(jobs)))


def main():
    global deadline
    deadline = monotonic() + 1800
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--checkpoint-root", type=Path)
    ap.add_argument("--native-site", type=Path, required=True)
    ap.add_argument("--device", choices=("xpu", "cpu"), default="xpu")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    ap.add_argument("--phase", choices=("smoke", "collect", "fit", "all"), default="all")
    args = ap.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.native_site.is_dir():
        ap.error("native renderer site-packages is missing")
    sys.path.append(str(args.native_site.resolve()))
    from obruxo_training.benchmark import MemoryMonitor

    progress = Progress(args.output)
    progress.stage_count = 7
    memory = MemoryMonitor()
    memory.start()
    try:
        counts = {"train": 6, "development": 0, "test": 0} if args.phase == "smoke" else COUNTS
        rows = plan(counts)
        identity = {"counts": counts, "seed": SEED, "renderer": FULL_PRESET_RENDERER_ID, "native_float_grid": "float32; quarter-step raw LFO rate",
                    "recipes": rows, "recipe_sha256": canonical_sha256(rows)}
        write_once(args.output / "dataset-plan.json", identity)
        with renderer(args.output, args.workers) as render:
            if args.phase in ("smoke", "collect", "all"):
                collect(args.output, rows, render, progress, 8)
            if args.phase in ("fit", "all"):
                if args.checkpoint_root is None:
                    ap.error("--checkpoint-root is required to fit")
                from issue193_routing_experiment import compare

                compare(args, rows, render, progress, memory)
        progress.update(progress.total, state="complete", message=args.phase)
    except InterruptedError as error:
        progress.update(progress.done, state="stopped", message=str(error))
        raise
    except Exception as error:
        progress.failures += 1
        progress.update(progress.done, state="failed", message=str(error))
        raise
    finally:
        memory.close()


if __name__ == "__main__":
    sys.modules.setdefault('run_issue193_routing', sys.modules[__name__])
    main()
