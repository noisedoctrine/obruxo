"""Score original/reconstruction CIR cosine with the locked retrieval runtime."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.io import wavfile
import torch


TRAINING = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TRAINING), str(TRAINING.parent / "modelling/frozen_encoder_retrieval")]

from frozen_retrieval.encoders import (load_adapter, load_checkpoint_lock, resolve_checkpoint,
                                       resolve_source_checkout)
from obruxo_training.reconstruction_metrics import SAMPLE_RATE, cosine_similarity


def _extract_one(adapter, path):
    return adapter.extract(Path(path))["official_clip"]


def extract_many(adapter, paths, executor):
    return list(executor.map(_extract_one, [adapter] * len(paths), paths))


def score(adapter, manifest, output, references, executor):
    originals = output.parent / "cir-reference-wavs"
    originals.mkdir(exist_ok=True)
    reference_paths, reference_cases = [], []
    for row in manifest:
        case = row["case"]
        if case not in references:
            path = originals / f"{case}.wav"
            wavfile.write(path, SAMPLE_RATE, np.load(row["original_path"], allow_pickle=False))
            reference_paths.append(path)
            reference_cases.append(case)
    for case, vector in zip(reference_cases, extract_many(adapter, reference_paths, executor)):
        references[case] = vector
    estimates = extract_many(adapter, [Path(row["wave_path"]) for row in manifest], executor)
    return {row["case"]: cosine_similarity(references[row["case"]], vector)
            for row, vector in zip(manifest, estimates)}


def write(path, record):
    temporary = path.with_suffix(".cir.tmp")
    temporary.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def merge_validation(path, cases, metric_key="cir_cosine"):
    if not path.is_file():
        return
    validation = json.loads(path.read_text(encoding="utf-8"))
    for row in validation["cases"]:
        row[metric_key] = cases[f"{row['pair_id']}-{row['clip_role']}"]
    valid = [value for value in cases.values() if value is not None]
    validation["metrics"].update({metric_key: float(np.mean(valid)) if valid else None,
                                   f"{metric_key}_valid": len(valid)})
    write(path, validation)


def follow(run):
    seen = set()
    while True:
        for path in sorted(run.glob("waveforms-*.json"), key=lambda item: item.stat().st_mtime):
            name = path.stem.removeprefix("waveforms-")
            if name not in seen:
                seen.add(name)
                yield name
        status = run / "status.json"
        if status.is_file() and json.loads(status.read_text(encoding="utf-8"))["state"] in {
            "analysis_required", "incomplete", "blocked", "failed", "complete",
        }:
            return
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True,
                        help="run directory; repeat to share reference embeddings across runs")
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--encoder", choices=("cir_ast", "clap_music"), default="cir_ast")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="concurrent independent audio extractions")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--models", nargs="+")
    mode.add_argument("--follow", action="store_true", help="score validation manifests as training produces them")
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.follow and len(args.run) != 1:
        parser.error("--follow accepts exactly one --run directory")
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(3)
    if args.device == "cpu" and args.workers > 1:
        torch.set_num_threads(1)
    model = args.encoder
    metric_key = "cir_cosine" if model == "cir_ast" else "clap_cosine"
    metric_label = "CIR" if model == "cir_ast" else "CLAP"
    root = args.checkpoint_root.resolve()
    lock = load_checkpoint_lock(root / "checkpoint-lock.json")
    checkpoint, entry, digest = resolve_checkpoint(model, root, lock)
    adapter = load_adapter(model, checkpoint, entry, digest, checkpoint_root=root, device=args.device,
                           source_root=resolve_source_checkout(root, entry))
    references = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for run in args.run:
            for name in follow(run) if args.follow else args.models:
                output = run / f"{metric_label.lower()}-{name}.json"
                if output.exists():
                    merge_validation(run / f"validation-{name}.json",
                                     json.loads(output.read_text(encoding="utf-8"))["cases"], metric_key)
                    continue
                manifest_path = run / f"waveforms-{name}.json"
                deadline = time.monotonic() + args.wait_seconds
                while not manifest_path.is_file() and time.monotonic() < deadline:
                    time.sleep(2)
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                cases = score(adapter, manifest, output, references, executor)
                write(output, {"checkpoint_sha256": digest, "cases": cases})
                merge_validation(run / f"validation-{name}.json", cases, metric_key)
                print(f"{run.name}/{name}: {sum(value is not None for value in cases.values())}/{len(cases)} {metric_label} scores", flush=True)


if __name__ == "__main__":
    main()
