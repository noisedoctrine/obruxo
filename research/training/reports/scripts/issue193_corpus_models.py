"""Shared audio conditioning and five modulation graph predictors."""
import torch
from torch import nn
from torch.nn import functional as F

from issue193_corpus_data import CAP, EDGES, SOURCES, parent, source

ARMS = ("edge", "autoregressive", "editor", "render_editor", "flow")
STOP = EDGES
WIDTH = 96


def legal_graph(scores, depths, threshold=0.):
    result, sources = {}, set()
    ranking = scores.argsort()[::-1]
    for _ in range(CAP):
        for edge in ranking:
            edge = int(edge)
            origin, dependency = source(edge), parent(edge)
            if edge in result or scores[edge] <= threshold or (len(sources) == 2 and origin not in sources):
                continue
            if dependency is not None and dependency not in result:
                continue
            result[edge] = float(depths[edge])
            sources.add(origin)
            break
        else:
            break
    return result


def edit(graph, proposal, scores, depths):
    diffs = []
    for edge in graph.keys() - proposal.keys():
        if all(parent(other) != edge for other in graph):
            diffs.append((-float(scores[edge]), edge, None))
    for edge in proposal.keys() - graph.keys():
        dependency = parent(edge)
        origins = {source(key) for key in graph}
        if len(graph) < CAP and (dependency is None or dependency in graph):
            if source(edge) in origins or len(origins) < 2:
                diffs.append((float(scores[edge]), edge, proposal[edge]))
    for edge in proposal.keys() & graph.keys():
        magnitude = abs(graph[edge] - depths[edge])
        if magnitude > .04:
            diffs.append((float(magnitude), edge, proposal[edge]))
    if not diffs:
        return graph
    _, edge, depth = max(diffs, key=lambda row: row[0])
    revised = graph.copy()
    if depth is None:
        del revised[edge]
    else:
        revised[edge] = depth
    return revised


def graph_array(graphs, device):
    result = torch.zeros((len(graphs), EDGES, 2), dtype=torch.float32)
    for index, graph in enumerate(graphs):
        for edge, depth in graph.items():
            result[index, edge, 0] = 1
            result[index, edge, 1] = depth
    return result.to(device)


def sequence(graph):
    result = sorted(graph)
    return result + [STOP] * (CAP + 1 - len(result))


def decoder():
    return nn.TransformerDecoder(
        nn.TransformerDecoderLayer(WIDTH, 4, 2 * WIDTH, dropout=0, norm_first=True, batch_first=True),
        3, norm=nn.LayerNorm(WIDTH))


class Predictor(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.audio = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, WIDTH))
        self.stereo = nn.Linear(12, WIDTH)
        self.lfo = nn.Linear(26, WIDTH)
        self.position = nn.Parameter(torch.randn(16, WIDTH) * .02)
        self.edges = nn.Embedding(EDGES + 1, WIDTH)
        self.register_buffer("origins", torch.tensor([source(edge) for edge in range(EDGES)]))
        self.register_buffer("parents", torch.tensor([source(parent(edge)) if parent(edge) is not None else SOURCES
                                                     for edge in range(EDGES)]))
        self.context = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 2))
        if arm == "autoregressive":
            self.sequence_decoder = decoder()
            self.step = nn.Parameter(torch.randn(CAP + 1, WIDTH) * .02)
            self.label = nn.Linear(WIDTH, EDGES + 1)
            self.depth = nn.Linear(WIDTH, EDGES)
            self.prev_depth = nn.Linear(1, WIDTH)
        if arm in ("editor", "render_editor"):
            self.graph_decoder = decoder()
            self.state = nn.Linear(2, WIDTH)
            self.feedback = nn.Linear(12, WIDTH)
        if arm == "flow":
            layer = nn.TransformerEncoderLayer(WIDTH, 4, 2 * WIDTH, batch_first=True, norm_first=True, dropout=0)
            self.node_encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
            self.state = nn.Linear(3, WIDTH)
            self.flow_context = nn.Linear(WIDTH, WIDTH)

    def memory(self, audio, stereo, lfos):
        anchors = self.audio(audio.float()) + self.stereo(stereo.float()) + self.position
        nodes = self.lfo(lfos.float())
        return torch.cat((anchors, nodes), 1), nodes

    def ar(self, memory, tokens, depths):
        size = tokens.shape[1]
        context = self.edges(tokens) + self.step[:size] + self.prev_depth(depths[..., None])
        mask = torch.ones((size, size), device=context.device, dtype=torch.bool).triu(1)
        hidden = self.sequence_decoder(context, memory, tgt_mask=mask)
        return self.label(hidden), self.depth(hidden).tanh()

    def forward(self, audio, stereo, lfos, *, current=None, feedback=None, time=None):
        memory, nodes = self.memory(audio, stereo, lfos)
        nodes = F.pad(nodes, (0, 0, 0, 1))
        query = self.edges.weight[:EDGES][None] + nodes[:, self.origins] + nodes[:, self.parents]
        if self.arm == "flow":
            state = self.state(torch.cat((current, time[:, None, None].expand(-1, EDGES, 1)), -1))
            # Pool incoming proposals by source. Attention communicates between LFO nodes.
            pooled = (query + state).reshape(query.shape[0], -1, WIDTH)
            groups = F.one_hot(self.origins, SOURCES).to(query) / (EDGES / SOURCES)
            events = torch.einsum("bed,es->bsd", pooled, groups)
            summary = self.node_encoder(torch.cat((memory, events), 1))[:, -SOURCES:]
            value = query + state + self.flow_context(summary[:, self.origins])
        elif self.arm in ("editor", "render_editor"):
            # The input lists the current graph's nonempty edges plus an always-valid empty token.
            keys = current[:, :, 0].topk(CAP, dim=1).indices
            values = current.gather(1, keys[..., None].expand(-1, -1, 2))
            graph = (self.edges(keys) + self.state(values)) * values[..., :1]
            memory = torch.cat((memory, graph), 1)
            if feedback is not None:
                memory = torch.cat((memory, self.feedback(feedback.float()) + self.position), 1)
            # A short attention sequence contextualizes audio, LFOs and current routes.
            memory = self.graph_decoder(memory, memory)
            value = query + self.state(current) + self.context(query, memory, memory, need_weights=False)[0]
        else:
            value = query + self.context(query, memory, memory, need_weights=False)[0]
        result = self.readout(value)
        return result[..., 0], result[..., 1] if self.arm == "flow" else result[..., 1].tanh()


def flow_loss(model, audio, stereo, lfos, target, rng):
    time = torch.rand((len(target),), generator=rng).to(target.device)
    choose_target = torch.rand(target.shape[:2], generator=rng).to(target.device) < time[:, None]
    prior = torch.rand(target.shape[:2], generator=rng).to(target.device) < .006
    noise = torch.randn(target.shape[:2], generator=rng).to(target.device)
    depth = torch.lerp(noise, target[..., 1], time[:, None])
    current = torch.stack((torch.where(choose_target, target[..., 0], prior.float()), depth), -1)
    logits, velocity = model(audio, stereo, lfos, current=current, time=time)
    active = target[..., 0]
    classification = F.binary_cross_entropy_with_logits(logits, active, pos_weight=logits.new_tensor(32.))
    velocity_loss = (velocity - (target[..., 1] - noise)).square()
    return (classification
            + 2 * (velocity_loss * active).sum() / active.sum().clamp_min(1)
            + .05 * velocity_loss.mean())


@torch.no_grad()
def sample_flow(model, audio, stereo, lfos, rng):
    shape = (len(audio), EDGES)
    discrete = (torch.rand(shape, generator=rng).to(audio.device) < .006).float()
    depth = torch.randn(shape, generator=rng).to(audio.device)
    for step in range(8):
        time = torch.full((len(audio),), step / 8, device=audio.device)
        logits, velocity = model(audio, stereo, lfos, current=torch.stack((discrete, depth), -1), time=time)
        # The conditional probability path mixes the sparse prior with the target.
        # A replacement can revise an edge that changed in an earlier step.
        replace = torch.rand(shape, generator=rng).to(audio.device) < 1 / (8 - step)
        sample = torch.rand(shape, generator=rng).to(audio.device) < (logits - 3.4657359).sigmoid()
        discrete = torch.where(replace, sample.float(), discrete)
        depth += velocity / 8
    return ((2 * discrete - 1) * (1 + logits.abs())).cpu().numpy(), depth.clamp(-1, 1).cpu().numpy()
