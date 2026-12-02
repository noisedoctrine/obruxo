"""Native targets, a playback-clock check, and budget-matched proposal refinement."""
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from issue193_corpus_data import midi, schema
from issue193_corpus_prepare import distance, mel
from issue193_wide_data import load_document
from issue195_bank import WINDOW, patch
from issue197_models import GRID, LABELS, state, timing
from obruxo_training.reproducibility import FULL_PHASE_CONTROL


def host(args, source, domain):
    if domain == "corpus":
        return source, load_document(args.corpus, source)
    doc = schema().template()
    doc["settings"].update({**FULL_PHASE_CONTROL, "filter_1_on": 1., "filter_1_cutoff": 72.,
                            "filter_1_resonance": .15, "osc_1_destination": 0., "osc_1_level": .25})
    surface = {"lfo": 1, "slots": [1, 2], "targets": {"cutoff": "filter_1_cutoff",
               "pitch": "osc_1_tune", "volume": "osc_1_level"}}
    return {**source, "surface": surface}, doc


def draw(render, row, doc, depths, candidates, view, tag):
    jobs = []
    for i, s in enumerate(candidates):
        r = {**row, "rate": s["rate"], "strength": s["strength"]}
        labels = () if s["label"] == "off" else (s["label"],)
        jobs.append((f"{row['id']}/{tag}/{view}/{i}", patch(doc, r, s["curve"], labels, depths), midi(row["id"], view)))
    return render(jobs)


def spectrum(wave):
    if wave is None:
        return None
    mono = wave[:WINDOW].mean(axis=1, keepdims=True)
    return [s[0] for s in mel(np.pad(mono, ((0, WINDOW - len(mono)), (0, 0))))]


def descriptor(spec):
    return np.stack([chunk.mean(0) for chunk in np.array_split(spec[0], 24)])


def clock_check(args, example, depths, render):
    row, doc = host(args, example, "simple")
    shape = np.interp(GRID, [0., .18, .31, .68, .83, 1.], [.1, .95, .7, .22, .85, .1])
    observations = []
    for rate, phase in ((.75, .125), (-.25, .25)):
        r = {**row, "phase": phase, "rate": rate, "strength": 1.}
        s = state(shape, "volume", rate, 1.)
        wave = draw(render, r, doc, depths, [s], 0, "clock")[0]
        if wave is None:
            raise RuntimeError("Playback-clock calibration render rejected")
        mono = wave[:WINDOW].mean(1)
        envelope = np.sqrt(gaussian_filter1d(mono**2, 160).clip(0))[::256]
        observations.append((r, envelope))
    trials = []
    for sign in (-1, 1):
        for phase_sign in (-1, 1):
            for delay in (0., .005, .01, .02):
                clock = dict(sign=sign, phase_sign=phase_sign, delay=delay)
                corrs = []
                for r, envelope in observations:
                    keep, phases = timing(r, clock, len(envelope))
                    corrs.append(float(np.corrcoef(envelope[keep], np.interp(phases, GRID, shape))[0, 1]))
                trials.append({**clock, "correlations": corrs, "score": abs(float(np.mean(corrs)))})
    best = max(trials, key=lambda row: row["score"])
    if not np.isfinite(best["score"]) or best["score"] < .75:
        raise RuntimeError(f"Native LFO clock check failed: {best}")
    return best


def score(reference, candidate):
    return None if reference is None or candidate is None else distance(reference, candidate)


def search(render, row, doc, depths, target, starts, mutate, tag):
    def assess(states, round_name):
        waves = draw(render, row, doc, depths, states, 0, tag + round_name)
        return [score(target, spectrum(w)) for w in waves]

    initial = assess(starts, "/initial")
    valid = sorted((v, i) for i, v in enumerate(initial) if v is not None)
    if not valid:
        return {}, {"initial": initial, "revisions": []}
    best = starts[valid[0][1]]
    revised = [mutate(starts[valid[i % min(2, len(valid))][1]], i) for i in range(len(starts))]
    losses = assess(revised, "/revision")
    choices = [(v, i) for i, v in enumerate(losses) if v is not None]
    final = revised[min(choices)[1]] if choices and min(choices)[0] < valid[0][0] else best
    return {"first": starts[0], "ranked": best, "revised": final}, {"initial": initial, "revisions": losses}


def spline(curve):
    knots = np.linspace(0, 1, 8)
    return CubicSpline(knots, np.interp(knots, GRID, curve), bc_type="natural")(GRID).clip(0, 1)


class Codebook:
    def __init__(self, bank):
        self.bank = bank
        self.codes = {}

    @lru_cache(maxsize=4096)
    def encode(self, shape):
        return self.bank.encode(np.array(shape))[0][0]

    def store(self, code):
        curve = self.bank.decode([code])[0]
        self.codes[tuple(curve.tolist())] = code
        return curve.tolist()

    def project(self, curve):
        return self.store(self.encode(tuple(curve)))

    def mutate(self, curve, rng):
        code = self.codes[tuple(curve)]
        layer = int(rng.integers(17))
        indices, phases, gains = list(code.indices), list(code.phases), list(code.gains)
        phases[layer] = float((phases[layer] + rng.normal(0, .06)) % 1)
        if rng.random() < .55:
            indices[layer] = int(rng.integers(32 if layer == 0 else 8))
        if layer:
            gains[layer-1] = float(np.clip(gains[layer-1] + rng.normal(0, .3), -2, 2))
        return self.store(replace(code, indices=tuple(indices), phases=tuple(phases), gains=tuple(gains)))


def edit(s, rng, kind, codebook, joint=False, i=0):
    curve = np.asarray(s["curve"])
    if kind == "code":
        curve = codebook.mutate(s["curve"], rng)
    else:
        noise = np.interp(GRID, np.linspace(0, 1, 8), rng.normal(0, .14, 8))
        curve = (np.roll(curve, int(rng.integers(-6, 7))) + noise).clip(0, 1)
        if kind == "spline":
            curve = spline(curve)
        else:
            curve = (curve + rng.normal(0, .025, len(curve))).clip(0, 1)
    label, rate, strength = s["label"], s["rate"], s["strength"]
    if joint:
        if i % 3 == 0:
            label = rng.choice([v for v in LABELS if v != label])
        rate = np.clip(rate + rng.normal(0, .25), -.25, .75)
        strength = np.clip(strength + rng.normal(0, .17), .7, 1.35)
    return state(curve, label, rate, strength)
