"""Sparse typed route predictions and a shared single-edit architecture."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from issue193_wide_data import CAP, canonical, position, vocabulary
from issue193_wide_prepare import erase

ARMS = ("one_pass", "editor", "listening")
SEEDS = (193, 733)
WIDTH = 96


@dataclass
class InputBatch:
    audio: torch.Tensor
    stereo: torch.Tensor
    lfos: torch.Tensor
    base: torch.Tensor

    def take(self, indices):
        return InputBatch(self.audio[indices], self.stereo[indices], self.lfos[indices], self.base[indices])


def inputs(rows, device):
    return InputBatch(*(torch.as_tensor(np.stack([row[key] for row in rows]), device=device)
                        for key in ("feature", "stereo", "lfos", "base")))


def graphs(values, device):
    array = np.zeros((len(values), CAP, 6), dtype=np.float32)
    lengths = np.array([len(graph) for graph in values], dtype=np.int64)
    for i, graph in enumerate(values):
        if graph:
            array[i, :len(graph)] = graph
    return torch.from_numpy(array).to(device), torch.from_numpy(lengths).to(device)


class Fields(nn.Module):
    def __init__(self):
        super().__init__()
        sources, destinations, _, _ = vocabulary()
        self.source = nn.Linear(WIDTH, len(sources))
        self.destination = nn.Linear(WIDTH, len(destinations))
        self.nested = nn.Linear(WIDTH, CAP * 2)
        self.continuous = nn.Linear(WIDTH, 2)
        self.flags = nn.Linear(WIDTH, 2)

    def forward(self, hidden):
        return (self.source(hidden), torch.cat((self.destination(hidden), self.nested(hidden)), -1),
                self.continuous(hidden).tanh(), self.flags(hidden))


class RouteModel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        sources, destinations, base, _ = vocabulary()
        self.audio = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, WIDTH))
        self.stereo = nn.Linear(12, WIDTH)
        self.lfo = nn.Linear(26, WIDTH)
        self.base = nn.Sequential(nn.Linear(len(base), WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.temporal = nn.Parameter(torch.randn(16, WIDTH) * .02)
        self.lfo_positions = nn.Parameter(torch.randn(8, WIDTH) * .02)
        self.queries = nn.Parameter(torch.randn(CAP + 1, WIDTH) * .02)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(WIDTH, 4, WIDTH * 2, batch_first=True, dropout=0., norm_first=True),
            3, norm=nn.LayerNorm(WIDTH))
        self.fields = Fields()
        if arm == "one_pass":
            self.count = nn.Linear(WIDTH, CAP + 1)
        else:
            self.current_source = nn.Embedding(len(sources), WIDTH)
            self.current_destination = nn.Embedding(len(destinations) + CAP * 2, WIDTH)
            self.current_attributes = nn.Linear(4, WIDTH)
            self.current_position = nn.Parameter(torch.randn(CAP, WIDTH) * .02)
            self.feedback = nn.Linear(12, WIDTH)
            self.action = nn.Linear(WIDTH, 4)
            self.index = nn.Linear(WIDTH, CAP)

    def forward(self, batch, current=None, lengths=None, feedback=None):
        temporal = self.audio(batch.audio.float()) + self.stereo(batch.stereo) + self.temporal
        memory = torch.cat((temporal, self.lfo(batch.lfos) + self.lfo_positions,
                            self.base(batch.base)[:, None]), 1)
        memory_mask = None
        if self.arm != "one_pass":
            encoded = (self.current_source(current[..., 0].long()) + self.current_destination(current[..., 1].long())
                       + self.current_attributes(current[..., 2:]) + self.current_position)
            live = torch.arange(CAP, device=temporal.device)[None] < lengths[:, None]
            current_audio = self.feedback(feedback) + self.temporal
            memory = torch.cat((memory, encoded, current_audio), 1)
            memory_mask = F.pad(~live, (25, 16), value=False)
            hidden = self.decoder(self.queries[:1].expand(len(temporal), -1, -1), memory,
                                  memory_key_padding_mask=memory_mask)[:, 0]
            return self.action(hidden), self.index(hidden), self.fields(hidden)
        hidden = self.decoder(self.queries.expand(len(temporal), -1, -1), memory,
                              memory_key_padding_mask=memory_mask)
        return self.count(hidden[:, 0]), self.fields(hidden[:, 1:])


def field_loss(prediction, target):
    origin, dest, continuous, flags = prediction
    if target.shape[0] == 0:
        return continuous.sum() * 0
    return (F.cross_entropy(origin, target[:, 0].long()) + F.cross_entropy(dest, target[:, 1].long())
            + 3 * F.mse_loss(continuous, target[:, 2:4]) + F.binary_cross_entropy_with_logits(flags, target[:, 4:]))


def one_pass_loss(prediction, target, counts):
    count_logits, fields = prediction
    live = torch.arange(CAP, device=counts.device)[None] < counts[:, None]
    per_case = F.cross_entropy(count_logits, counts, reduction="none")
    empty = counts == 0
    positives = (~empty).sum()
    negatives = empty.sum()
    count_loss = .5 * ((per_case * ~empty).sum() / positives.clamp_min(1)
                       + (per_case * empty).sum() / negatives.clamp_min(1))
    return count_loss + field_loss(tuple(x[live] for x in fields), target[live])


def editor_loss(prediction, operation, route_index, target):
    actions, indices, fields = prediction
    choose = (operation == 2) | (operation == 3)
    replace = (operation == 1) | (operation == 3)
    route_loss = F.cross_entropy(indices[choose], route_index[choose]) if choose.any() else indices.sum() * 0
    return F.cross_entropy(actions, operation) + route_loss + field_loss(tuple(x[replace] for x in fields), target[replace])


def legal_destination(logits, length, max_parent):
    direct = len(vocabulary()[1])
    scope = min(length, max_parent)
    return int(logits[:direct + 2 * scope].argmax())


def field_choice(fields, length, max_parent):
    origin, destination, continuous, flags = fields
    return (int(origin.argmax()), legal_destination(destination, length, max_parent),
            float(continuous[0]), float(continuous[1]), int(flags[0] > 0), int(flags[1] > 0))


@torch.no_grad()
def one_pass(model, batch, threshold):
    counts, fields = model(batch)
    counts = counts.softmax(-1).cpu().numpy()
    fields = tuple(x.cpu().numpy() for x in fields)
    result = []
    for index, probabilities in enumerate(counts):
        length = int(probabilities[1:].argmax()) + 1 if 1 - probabilities[0] >= threshold else 0
        routes = [field_choice(tuple(value[index, step] for value in fields), step, step) for step in range(length)]
        result.append(canonical(tuple(routes)))
    return result, 1 - counts[:, 0]


def edit_routes(graph, operation, route_logits, field_values):
    length = len(graph)
    permitted = {0}
    if length < CAP:
        permitted.add(1)
    if length:
        permitted.update((2, 3))
    action = max(sorted(permitted), key=lambda index: operation[index])
    if action == 0:
        return graph, True
    if action == 1:
        route = field_choice(field_values, length, length)
        return canonical((*graph, route)), False
    if action == 2:
        parents = {position(edge[1]) for edge in graph}
        row = max((i for i in range(length) if i not in parents), key=lambda i: route_logits[i])
        return erase(graph, row), False
    row = int(route_logits[:length].argmax())
    result = list(graph)
    # Earlier parents keep insertion and redirection acyclic.
    result[row] = field_choice(field_values, length, row)
    return canonical(tuple(result)), False


@torch.no_grad()
def editor_step(model, batch, current, feedback):
    array, lengths = graphs(current, batch.audio.device)
    operations, route_ids, fields = model(batch, array, lengths, feedback)
    parts = [x.cpu().numpy() for x in (operations, route_ids, *fields)]
    return [edit_routes(graph, op, indices, values)
            for graph, (op, indices, *values) in zip(current, zip(*parts, strict=True), strict=True)]
