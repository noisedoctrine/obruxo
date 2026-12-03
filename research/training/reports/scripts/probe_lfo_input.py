"""Measure the evidence about a known filter LFO in the encoder's actual input."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "corpus", "native-site", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    research = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(research / name) for name in ("training", "data_generation", "modelling/frozen_encoder_retrieval")]
    sys.path.append(str(args.native_site.resolve()))
    from issue193_corpus_data import midi
    from issue193_corpus_prepare import distance, load_features, mel, renderer
    from issue193_lfo_native import mute, prepare_document, with_curve
    from issue193_wide_data import request

    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_features(args.run / "native-plan.pt")["rows"]
    results = []
    with renderer(args.output, 4, request_for=request) as render:
        for fold in ("train", "dev"):
            eligible = []
            for row in sorted(rows, key=lambda r: r["id"]):
                if row["fold"] == fold and row["native"] == "controlled":
                    cache = load_features(args.run / "native-cache" / f"{row['id']}-controlled.pt")
                    if cache["data"]:
                        eligible.append((row, cache["data"][0]["target"]))
            for row, target in eligible[:16]:
                doc = prepare_document(args, row)
                slot, lfo, _ = row["route"]
                conditions = {"source": doc, "repeat": doc, "mute": mute(doc, slot),
                              "grid": with_curve(doc, lfo, target), "reverse": with_curve(doc, lfo, target[::-1].copy())}
                waves = render([(f"{row['id']}/{name}", patch, midi(row["id"], 0)) for name, patch in conditions.items()])
                # Match the encoder's mono mix and first three seconds at native rate.
                spectra = [None if w is None else mel(w[:132300].mean(axis=1, keepdims=True)) for w in waves]
                ref = spectra[0]
                record = {"id": row["id"], "fold": fold}
                if all(s is not None for s in spectra):
                    floor = max(1e-5, .01 * np.mean([s.mean() for s in ref]))
                    noise = distance(ref, spectra[1])
                    record.update(floor=float(floor), repeat=noise, mute=distance(ref, spectra[2]),
                                  reverse=distance(spectra[3], spectra[4]))
                results.append(record)
                (args.output / "input-probes.json").write_text(json.dumps(results, indent=2))
                print(f"{fold} {len(results)}", flush=True)


if __name__ == "__main__":
    run()
