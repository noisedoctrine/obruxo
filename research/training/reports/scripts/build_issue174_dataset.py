"""Build an offline dataset of basic Vital renders and matched codec stress copies."""

# ruff: noqa: E402
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.io import wavfile

RESEARCH = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(RESEARCH / "data_generation"), str(RESEARCH / "training")]

from obruxo_data.hashing import canonical_sha256
from obruxo_data.midi import Performance
from obruxo_data.render.qa import audio_float32_sha256
from obruxo_training.atomic_io import replace_file
from obruxo_training.audit import write_json
from obruxo_training.codec import PilotCodec, PilotTarget
from obruxo_training.surrogate_codec import SurrogateCodec
from obruxo_training.surrogate_pilot import Progress, native_session

from issue174_dataset_plan import make_plan
from run_issue174_inverse import audio_identity, freeze, read_json
from frozen_retrieval.encoders import file_sha256


RATE = 44_100
BITRATES = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
WORKERS = 2


def lame(binary, *args, pcm=None):
    return subprocess.run([str(binary), *map(str, args)], input=pcm, capture_output=True, check=True, timeout=20,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout


def verify_cbr(path, kbps):
    data = path.read_bytes()
    pos = 0
    while pos + 4 <= len(data):
        header = data[pos:pos + 4]
        index = header[2] >> 4
        if (header[0] != 255 or (header[1] & 254) != 250 or index >= len(BITRATES) or BITRATES[index] != kbps
                or header[2] & 12 or header[3] & 192 == 192):
            raise ValueError(f"invalid MPEG-1 Layer III stereo CBR {kbps} frame in {path.name} at {pos}")
        pos += 144_000 * kbps // RATE + ((header[2] >> 1) & 1)
    if not pos or pos != len(data):
        raise ValueError(f"incomplete MP3 frames in {path.name}")


def write_audio(path, audio, audio_format, binary):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial" + path.suffix)
    if audio_format == "wav":
        wavfile.write(temporary, RATE, audio)
    else:
        if temporary.exists():
            temporary.unlink()
        pcm = io.BytesIO()
        wavfile.write(pcm, RATE, audio)
        lame(binary, "--silent", "--cbr", "-b", audio_format, "-m", "s", "-", temporary, pcm=pcm.getvalue())
        verify_cbr(temporary, int(audio_format))
        decoded = temporary.with_suffix(".decoded.wav")
        try:
            lame(binary, "--silent", "--decode", temporary, decoded)
            decoded_rate, decoded_audio = wavfile.read(decoded)
            if decoded_rate != RATE or decoded_audio.shape != audio.shape or not np.any(decoded_audio):
                raise ValueError(f"decoded sample rate, duration, or signal differs for {path.name}")
        finally:
            decoded.unlink(missing_ok=True)
    replace_file(temporary, path)


def retained_audio(row, codec, pilot_dir, receipts):
    source_id = row["pilot_pair_id"]
    source = receipts[source_id + ":original"]
    path = pilot_dir / "audio" / f"{source_id}.wav"
    receipt = source["receipt"]
    target, performance = render_job(row)[1:]
    rate, audio = wavfile.read(path)
    if (rate != RATE or audio.dtype != np.float32 or audio.ndim != 2 or audio.shape[1] != 2
            or receipt["status"] != "accepted" or audio_float32_sha256(audio) != receipt["qa"]["audio_float32_sha256"]
            or receipt["provenance"]["request_id"] != audio_identity(codec, target, performance)):
        raise ValueError(f"prior pilot WAV does not match its render receipt: {source_id}")
    return audio, receipt


def render_job(row):
    return row["id"], PilotTarget.from_dict(row["target"]), Performance.from_dict(row["performance"])


def publish(out, row, audio, receipt, binary, plan_id):
    digest = audio_float32_sha256(audio)
    if digest != receipt["qa"]["audio_float32_sha256"]:
        raise ValueError(f"render digest differs from receipt for {row['id']}")
    paths = {}
    for kind, audio_format in (("main", row["format"]), ("stress", row["stress_format"])):
        if audio_format is None:
            continue
        folder = "audio" if kind == "main" else "codec-stress"
        ext = "wav" if audio_format == "wav" else "mp3"
        path = Path(folder, row["split"], row["id"] + "." + ext)
        write_audio(out / path, audio, audio_format, binary)
        paths[kind] = {"file": path.as_posix(), "sha256": file_sha256(out / path), "bytes": (out / path).stat().st_size,
                       "format": audio_format}
    record = {"plan_id": plan_id, "id": row["id"], "files": paths, "frames": len(audio), "source": receipt}
    write_json(out / "records" / (row["id"] + ".json"), record)


def verify_record(path, out, row, plan_id):
    record = read_json(path)
    kinds = {"main": row["format"], **({"stress": row["stress_format"]} if row["stress_format"] else {})}
    if (record["plan_id"] != plan_id or record["id"] != row["id"] or record["source"]["status"] != "accepted"
            or {kind: entry["format"] for kind, entry in record["files"].items()} != kinds):
        raise ValueError(f"published record differs from the frozen plan: {path.name}")
    for entry in record["files"].values():
        audio = out / entry["file"]
        if audio.stat().st_size != entry["bytes"] or file_sha256(audio) != entry["sha256"]:
            raise ValueError(f"corrupted published audio: {audio}")
    return record


def collect(out, rows, plan_id, codec, binary, pilot_dir, receipts, progress):
    with native_session(out, codec, workers=WORKERS) as render:
        for stage, split in enumerate(("train", "validation", "test"), 2):
            selected = [row for row in rows if row["split"] == split]
            progress.set(f"Render and encode {split}", len(selected), stage)
            pending = [row for row in selected if not (out / "records" / (row["id"] + ".json")).exists()]
            done = len(selected) - len(pending)
            progress.update(done)
            for start in range(0, len(pending), WORKERS):
                group = pending[start:start + WORKERS]
                new = [render_job(row) for row in group if row["pilot_pair_id"] is None]
                sounds = iter(render(new) if new else ())
                for row in group:
                    if row["pilot_pair_id"] is not None:
                        audio, receipt = retained_audio(row, codec, pilot_dir, receipts)
                    else:
                        audio, receipt = next(sounds)
                        if audio is None:
                            progress.failures += 1
                            progress.update(done, log=True, message=f"Retry {row['id']} ({receipt['status']})")
                            [(audio, receipt)] = render([render_job(row)])
                        if audio is None:
                            raise RuntimeError(f"native audio rejected for {row['id']}: {receipt.get('message', receipt['status'])}")
                    publish(out, row, audio, receipt, binary, plan_id)
                    done += 1
                    progress.update(done)


def verify(out, rows, plan_id, progress):
    reports = {}
    for split in ("train", "validation", "test"):
        selected = [row for row in rows if row["split"] == split]
        reports[split] = {"roots": len({row["state_id"] for row in selected}), "midi": len({row["midi_id"] for row in selected}),
                          "styles": dict(Counter(row["style"] for row in selected)), "main": Counter(), "stress": Counter(),
                          "total_bytes": 0, "reused_renders": sum(row["pilot_pair_id"] is not None for row in selected)}
    records = []
    for index, row in enumerate(rows, 1):
        record = verify_record(out / "records" / (row["id"] + ".json"), out, row, plan_id)
        report = reports[row["split"]]
        for kind, entry in record["files"].items():
            report[kind][entry["format"]] += 1
            report["total_bytes"] += entry["bytes"]
        records.append({**row, **record})
        progress.update(index)
    write_json(out / "manifest.json", {"plan_id": plan_id, "records": records})
    return reports


def run(args):
    source, out, binary, pilot_dir = (arg.resolve() for arg in (args.source, args.output, args.lame, args.pilot))
    if args.native_site is not None:
        sys.path.append(str(args.native_site.resolve(strict=True)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "records").mkdir(exist_ok=True)
    progress = Progress(out)
    progress.stage_count = 5
    started = perf_counter()
    try:
        progress.set("Freeze patch, MIDI and format assignments", 1, 1)
        codec = PilotCodec()
        outputs = source / "research/training/outputs"
        pool = outputs / "basic-confirmation-reserved-20261026"
        plan = make_plan(codec, read_json(pool / "pool.json"), read_json(pool / "reservation.json"),
                         read_json(outputs / "authored-expanded-20261013/pool.json"), read_json(pilot_dir / "plan.json"),
                         read_json(outputs / "issue172-surrogate-pilot-20261126/plan.json"))
        codec = SurrogateCodec(codec, expanded=False)
        plan.update(kind="issue174_offline_dataset_v1", sample_rate=RATE, render_workers=WORKERS,
                    lame={"file_sha256": file_sha256(binary), "version": lame(binary, "--version").decode().splitlines()[0]},
                    sources={name: file_sha256(Path(__file__).with_name(name))
                             for name in (Path(__file__).name, "issue174_dataset_plan.py")})
        rows = plan["rows"]
        plan_id = canonical_sha256(plan)
        freeze(out / "plan.json", {"plan_id": plan_id, "plan": plan})
        receipts = read_json(pilot_dir / "training-audio.json")
        progress.update(1)
        if args.plan_only:
            progress.update(1, state="complete", message="Plan verification")
            return
        if shutil.disk_usage(out).free < 3 * 1024**3:
            raise OSError("The offline build needs at least 3 GiB of available workspace storage")
        collect(out, rows, plan_id, codec, binary, pilot_dir, receipts, progress)
        progress.set("Verify receipts, audio hashes and split counts", len(rows), 5)
        reports = verify(out, rows, plan_id, progress)
        write_json(out / "summary.json", {"plan_id": plan_id, "splits": reports, "elapsed_seconds": perf_counter() - started,
                                         "retry_count": progress.failures})
        progress.update(len(rows), state="complete")
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "lame", "pilot"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--native-site", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    run(parser.parse_args())
