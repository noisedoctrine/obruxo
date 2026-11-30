"""Rescore held-out native renders using the same RMS gain match as MR-STFT."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

RESEARCH = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(RESEARCH / "data_generation"), str(RESEARCH / "training")]

from obruxo_data.midi import Performance
from obruxo_data.render.qa import audio_float32_sha256
from obruxo_training.audit import write_json
from obruxo_training.codec import PilotCodec, PilotTarget
from obruxo_training.surrogate_codec import SurrogateCodec
from obruxo_training.surrogate_pilot import Progress, native_session
from issue174_scaled_eval import mel_errors


def run(args):
    sys.path.append(str(args.native_site.resolve(strict=True)))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases").mkdir(exist_ok=True)
    progress = Progress(out)
    progress.stage_count = 2
    try:
        with gzip.open(args.cases, "rt", encoding="utf-8") as handle:
            recorded = json.load(handle)["wav"]
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        sources = {row["id"]: row for row in manifest["records"] if row["split"] == "test"}
        rows = [row for row in recorded if row["role"] == "transfer"]
        if len(rows) != 60:
            raise ValueError("Expected 60 changed-MIDI cases")
        codec = SurrogateCodec(PilotCodec(), expanded=False)
        progress.set("Render and rescore changed MIDI", len(rows), 1)
        with native_session(out, codec, workers=2) as render:
            for index, row in enumerate(rows, 1):
                path = out / "cases" / (row["case"] + ".json")
                if path.exists():
                    progress.update(index)
                    continue
                source = sources[row["case"]]
                rate, reference = wavfile.read(args.dataset / source["files"]["main"]["file"])
                if rate != 44_100 or audio_float32_sha256(reference) != source["source"]["qa"]["audio_float32_sha256"]:
                    raise ValueError(f"Reference receipt mismatch: {row['case']}")
                performance = Performance.from_dict(source["performance"])
                arms = {arm: score for arm, score in row["scores"].items() if arm not in {"template", "nearest-clap"}}
                jobs = [(row["case"] + ":" + arm, PilotTarget.from_dict(score["patch"]), performance)
                        for arm, score in arms.items()]
                scores = {}
                for start in range(0, len(jobs), 4):
                    chunk = jobs[start:start + 4]
                    outcomes = render(chunk)
                    if any(audio is None for audio, _ in outcomes):
                        progress.failures += 1
                        raise RuntimeError(f"Native render failed for {row['case']}")
                    waves = [audio for audio, _ in outcomes]
                    gain = [float(np.sqrt(np.mean(reference.astype(np.float64) ** 2))) /
                            max(float(np.sqrt(np.mean(wave.astype(np.float64) ** 2))), 1e-8) for wave in waves]
                    original = mel_errors(reference, waves)
                    matched = mel_errors(reference, [wave * g for wave, g in zip(waves, gain, strict=True)])
                    for (label, _, _), (_, receipt), plain, scaled, multiplier in zip(chunk, outcomes, original, matched, gain, strict=True):
                        arm = label.split(":", 1)[1]
                        scores[arm] = {"mel_log1p": plain, "gain_matched_mel_log1p": scaled,
                                       "original_mel_log1p": arms[arm]["mel_log1p"], "gain": multiplier,
                                       "audio_sha256": receipt["qa"]["audio_float32_sha256"]}
                write_json(path, {"case": row["case"], "root": row["root"], "scores": scores})
                progress.update(index)
        progress.set("Summarize matched MEL scores", 1, 2)
        data = [json.loads((out / "cases" / (row["case"] + ".json")).read_text(encoding="utf-8")) for row in rows]
        arms = tuple(data[0]["scores"])
        result = {arm: {key: float(np.mean([r["scores"][arm][key] for r in data]))
                        for key in ("mel_log1p", "gain_matched_mel_log1p", "original_mel_log1p")}
                  for arm in arms}
        errors = [abs(score["mel_log1p"] - score["original_mel_log1p"]) for row in data for score in row["scores"].values()]
        write_json(out / "summary.json", {"arms": result, "cases": len(data), "rerender_absolute_mel_difference":
                                          {"mean": float(np.mean(errors)), "max": float(max(errors)),
                                           "p95": float(np.quantile(errors, .95))}})
        progress.update(1, state="complete")
    except Exception as error:
        progress.update(progress.done, state="failed", message=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "manifest", "cases", "output", "native-site"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
