"""Framewise modulation regression, audio retrieval and conditional flow matching."""
from copy import deepcopy

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn

from issue193_corpus_data import midi
from obruxo_data.midi.timing import TempoMap

GRID = np.linspace(0, 1, 97)
KNOTS = np.linspace(0, 1, 16)
LABELS = ("cutoff", "pitch", "volume")


def state(curve, label, rate, strength):
    return {"curve": np.asarray(curve).clip(0, 1).tolist(), "label": label,
            "rate": float(rate), "strength": float(strength)}


def encode(s):
    return np.r_[np.interp(KNOTS, GRID, s["curve"]), np.eye(3)[LABELS.index(s["label"])],
                 s["rate"], s["strength"]].astype(np.float32)


def decode(y):
    return state(np.interp(GRID, KNOTS, y[:16]), LABELS[np.argmax(y[16:19])],
                 np.clip(y[19], -.25, .75), np.clip(y[20], .7, 1.35))


def timing(row, clock, count):
    perf = midi(row["id"], 0)
    duration = float(TempoMap.from_performance(perf).tick_to_seconds(perf.note_spans()[0].end_tick))
    t = np.arange(count) * 256 / 44100
    keep = (t >= .04) & (t < min(duration - .025, 3.))
    phase = ((t[keep] - clock["delay"]) * 2**(clock["sign"] * row["rate"]) +
             clock["phase_sign"] * row["phase"]) % 1
    return keep, phase


def frames(spec, keep):
    x = np.log1p(200 * np.asarray(spec, dtype=np.float32))[keep]
    smooth = gaussian_filter1d(x, 4, axis=0)
    return np.column_stack((smooth, smooth - smooth.mean(0), np.gradient(smooth, axis=0)))


class Temporal:
    def __init__(self, samples, clock):
        x, y = [], []
        for row, spec in samples:
            keep, phase = timing(row, clock, len(spec))
            x.append(frames(spec, keep)[::4])
            y.append(np.interp(phase[::4], GRID, row["anchor"]))
        x = np.concatenate(x)
        self.scale = StandardScaler().fit(x)
        self.model = Ridge(alpha=100.).fit(self.scale.transform(x), np.concatenate(y))
        self.clock = clock

    def predict(self, row, spec):
        keep, phase = timing(row, self.clock, len(spec))
        trace = self.model.predict(self.scale.transform(frames(spec, keep))).clip(0, 1)
        d = np.abs(GRID[:, None] - phase)
        weights = np.exp(-.5 * (np.minimum(d, 1 - d) / .022)**2)
        curve = (weights @ trace) / np.maximum(weights.sum(1), 1e-20)
        return curve, trace, phase


class Velocity(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(21 + width + 1, 160), nn.SiLU(),
                                 nn.Linear(160, 160), nn.SiLU(), nn.Linear(160, 21))

    def forward(self, x, time, condition):
        return self.net(torch.cat((x, time, condition), 1))


class Proposer:
    def __init__(self, training, validation, smoke=False):
        raw = np.stack([v[0].flatten() for v in training])
        self.scale = StandardScaler().fit(raw)
        self.pca = PCA(min(32, len(raw) - 1), random_state=197).fit(self.scale.transform(raw))
        self.states = [s for _, s in training]
        self.audio = self.features(raw)
        self.params = StandardScaler().fit(np.stack([encode(s) for s in self.states]))
        cond = torch.from_numpy(self.audio)
        y = torch.tensor(self.params.transform(np.stack([encode(s) for s in self.states])), dtype=torch.float32)
        vc = torch.from_numpy(self.features(np.stack([v.flatten() for v, _ in validation])))
        vy = torch.tensor(self.params.transform(np.stack([encode(s) for _, s in validation])), dtype=torch.float32)
        torch.manual_seed(197)
        eps, t = torch.randn_like(vy), torch.rand(len(vy), 1)
        self.net = Velocity(cond.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=.001)
        best, stale, snapshot = float("inf"), 0, None
        self.history = []
        for step in range(0, (16 if smoke else 800) + 1):
            if step % (4 if smoke else 40) == 0:
                with torch.no_grad():
                    dev = (self.net(eps.lerp(vy, t), t, vc) - (vy - eps)).square().mean().item()
                self.history.append({"step": step, "validation_loss": dev})
                if dev < best:
                    best, stale, snapshot = dev, 0, deepcopy(self.net.state_dict())
                else:
                    stale += 1
                if stale >= 4:
                    break
            idx = torch.randint(len(y), (min(64, len(y)),))
            data, context = y[idx], cond[idx]
            noise, time = torch.randn_like(data), torch.rand(len(idx), 1)
            loss = (self.net(noise.lerp(data, time), time, context) - (data - noise)).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        self.net.load_state_dict(snapshot)
        self.net.eval()

    def features(self, x):
        return np.clip(self.pca.transform(self.scale.transform(x)) /
                       np.sqrt(np.maximum(self.pca.explained_variance_, 1e-5)), -8, 8).astype(np.float32)

    def retrieve(self, feature, n, label=None):
        x = self.features(feature.reshape(1, -1))
        order = np.argsort(((self.audio - x)**2).mean(1))
        states, seen = [], set()
        for i in order:
            candidate = self.states[i]
            if label is not None and candidate["label"] != label:
                continue
            identity = tuple(candidate["curve"])
            if label is None:
                identity += (candidate["label"], candidate["rate"], candidate["strength"])
            if identity in seen:
                continue
            seen.add(identity)
            states.append(candidate)
            if len(states) == n:
                break
        return [states[i % len(states)] for i in range(n)]

    @torch.no_grad()
    def flow(self, feature, n, rng):
        c = torch.from_numpy(self.features(feature.reshape(1, -1))).repeat(n, 1)
        x = torch.tensor(rng.standard_normal((n, 21)), dtype=torch.float32)
        for i in range(16):
            x = x + self.net(x, torch.full((n, 1), i / 16), c) / 16
        return [decode(y) for y in self.params.inverse_transform(x.numpy())]
