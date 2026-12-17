"""Matched routing decoders over the same frozen CLAP grids."""

import torch
from torch import nn
from torch.nn import functional as F

from issue193_routing_data import AMOUNT_CAP, BASE, DESTINATIONS, SHAPES, SLOTS, SOURCES

STOP = len(SOURCES)
WIDTH = 64
DEST_COUNT = len(DESTINATIONS) + len(SLOTS) - 1
COUNT = len(SLOTS)


def targets(patches, device):
    routes = torch.zeros((len(patches), COUNT, 3), dtype=torch.float32)
    routes[:, :, 0] = STOP
    sizes = []
    for index, patch in enumerate(patches):
        rows = patch["routes"]
        sizes.append(len(rows))
        if rows:
            routes[index, :len(rows)] = torch.tensor(rows)
    return {"base": torch.tensor([patch["base"] for patch in patches], device=device),
            "lfos": torch.tensor([patch["lfos"] for patch in patches], device=device),
            "routes": routes.to(device), "sizes": torch.tensor(sizes, device=device)}


class Decoder(nn.Module):
    def __init__(self, width, autoregressive):
        super().__init__()
        self.autoregressive = autoregressive
        self.audio = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, WIDTH))
        self.patch = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(),
                                   nn.Linear(WIDTH, len(BASE) + 2 * (len(SHAPES) + 2)))
        self.positions = nn.Parameter(torch.randn(COUNT, WIDTH) * .05)
        self.previous_source = nn.Embedding(STOP + 1, WIDTH)
        self.previous_destination = nn.Embedding(DEST_COUNT, WIDTH)
        self.previous_amount = nn.Linear(1, WIDTH)
        self.transformer = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(WIDTH, 4, 128, dropout=0., batch_first=True, norm_first=True), 2,
            norm=nn.LayerNorm(WIDTH))
        self.route = nn.Linear(WIDTH, STOP + 1 + DEST_COUNT + 1)

    def encode(self, audio):
        return self.audio(audio)

    def patch_outputs(self, encoded):
        output = self.patch(encoded.mean(1))
        base, lfos = output[:, :len(BASE)], output[:, len(BASE):].reshape(len(output), 2, len(SHAPES) + 2)
        return base.sigmoid(), lfos[..., :len(SHAPES)], lfos[..., len(SHAPES):].sigmoid()

    def route_outputs(self, encoded, rows):
        previous = torch.zeros_like(rows)
        previous[:, :, 0] = STOP
        mask = None
        if self.autoregressive:
            previous[:, 1:] = rows[:, :-1]
            mask = torch.ones((COUNT, COUNT), dtype=torch.bool, device=rows.device).triu(1)
        value = (self.positions + self.previous_source(previous[..., 0].long())
                 + self.previous_destination(previous[..., 1].long())
                 + self.previous_amount(previous[..., 2:]))
        output = self.route(self.transformer(value, encoded, tgt_mask=mask))
        return output[..., :STOP + 1], output[..., STOP + 1:-1], output[..., -1].tanh()

    def forward(self, audio, rows):
        encoded = self.encode(audio)
        return self.patch_outputs(encoded), self.route_outputs(encoded, rows)


def route_cost(predictions, target, autoregressive):
    source, destination, amount = predictions
    rows, sizes = target["routes"], target["sizes"]
    indices = torch.arange(COUNT, device=rows.device)[None, :]
    active = indices < sizes[:, None]
    considered = (indices <= sizes[:, None]) if autoregressive else torch.ones_like(active)
    src = F.cross_entropy(source.transpose(1, 2), rows[..., 0].long(), reduction="none")
    dst = F.cross_entropy(destination.transpose(1, 2), rows[..., 1].long(), reduction="none")
    # Give each complete graph comparable weight across route counts.
    exists = (src * considered).sum(1) / considered.sum(1).clamp_min(1)
    connections = ((dst + 2 * (amount - rows[..., 2]).square()) * active).sum(1) / active.sum(1).clamp_min(1)
    return exists + connections


def supervised(model, audio, target, *, routing_only=False):
    (base, shape, playback), routes = model(audio, target["routes"])
    loss = route_cost(routes, target, model.autoregressive).mean()
    if routing_only:
        return loss
    used = torch.stack([(target["routes"][..., 0] == source).any(1) for source in range(STOP)], dim=1)
    shape_error = F.cross_entropy(shape.transpose(1, 2), target["lfos"][..., 0].long(), reduction="none")
    playback_error = (playback - target["lfos"][..., 1:]).square().mean(-1)
    return loss + 2 * F.mse_loss(base, target["base"]) + ((shape_error + 2 * playback_error) * used).sum() / used.sum().clamp_min(1)


def choose(logits, rng):
    if rng is None:
        return int(logits.argmax().item())
    probs = (logits.float() / .85).softmax(-1).tolist()
    return rng.choices(range(len(probs)), weights=probs, k=1)[0]


@torch.inference_mode()
def predict(model, features, rng=None):
    encoded = model.encode(features)
    base, shapes, playback = model.patch_outputs(encoded)
    shapes = shapes[0].argmax(-1).tolist()
    patch = {"base": base[0].tolist(), "lfos": [[shape, *play] for shape, play in zip(shapes, playback[0].tolist(), strict=True)],
             "routes": []}
    rows = torch.zeros((1, COUNT, 3), device=features.device)
    outputs = model.route_outputs(encoded, rows)
    direct = {}
    chosen_depths = set()
    for index in range(COUNT):
        if model.autoregressive and index:
            outputs = model.route_outputs(encoded, rows)
        source = choose(outputs[0][0, index], rng)
        if source == STOP:
            break
        allowed = [dest for dest in range(AMOUNT_CAP) if dest not in direct]
        allowed.extend(AMOUNT_CAP + pos for pos in direct.values() if pos not in chosen_depths)
        if not allowed:
            break
        destination = allowed[choose(outputs[1][0, index, allowed], rng)]
        if destination < AMOUNT_CAP:
            direct[destination] = index
        else:
            chosen_depths.add(destination - AMOUNT_CAP)
        value = float(outputs[2][0, index].item())
        if rng is not None:
            value = max(-1., min(1., rng.gauss(value, .14)))
        if abs(value) < .03:
            value = .03 if value >= 0 else -.03
        patch["routes"].append([source, destination, value])
        rows[0, index] = torch.tensor((source, destination, value), device=features.device)
    return patch
