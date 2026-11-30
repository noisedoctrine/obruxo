"""Extract the three pinned encoder grids and fit comparable basic inverse heads."""

import torch
from torch import nn
from torch.nn import functional as F

from obruxo_training.surrogate_backbones import (
    WIDTH, ConformerBlock, ResidualMLPBlock, TransformerBlock,
)


ENCODERS = ("cir_ast", "clap_music", "vital_jepa_v7")
HEADS = {"MLP": ResidualMLPBlock, "Transformer": TransformerBlock, "Conformer": ConformerBlock}
TIME_BINS = 16


def read_tokens(adapter, path):
    waveform, _ = adapter._audio(path)
    signal = torch.from_numpy(waveform)
    model = adapter.model
    with torch.inference_mode():
        if adapter.name == "cir_ast":
            outputs, _ = model(signal[None])
            tokens = model.base_model.layernorm(outputs.hidden_states[-1])[0]
            projection = model.base_model.embeddings.patch_embeddings.projection
            freq, time = ((size - kernel) // stride + 1 for size, kernel, stride in zip(
                (model.config.num_mel_bins, model.config.max_length), projection.kernel_size,
                projection.stride, strict=True))
            return tokens[2:].reshape(freq, time, -1), tokens[:2]
        if adapter.name == "vital_jepa_v7":
            tokens = model.encode_tokens(signal)[0]
            count = model.global_tokens.shape[1]
            time = model.frames // model.patch_embed.proj.kernel_size[1]
            return tokens[count:].reshape(-1, time, tokens.shape[-1]), tokens[:count]
        # HTSAT's last layer norm precedes both frequency averaging and time interpolation.
        htsat = model.model.audio_branch
        captured = []
        handle = htsat.norm.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
        try:
            model.get_audio_embedding_from_data(x=[waveform], use_tensor=False)
        finally:
            handle.remove()
        tokens, = captured
        factor = 2 ** (len(htsat.depths) - 1)
        freq, time = (htsat.spec_size // factor // stride for stride in htsat.patch_stride)
        band_count = freq // htsat.freq_ratio
        grid = tokens[0].reshape(htsat.freq_ratio, band_count, time, -1)
        grid = grid.permute(1, 0, 2, 3).reshape(band_count, htsat.freq_ratio * time, -1)
        return grid, tokens.new_empty((0, tokens.shape[-1]))


def reduce_grid(grid, global_tokens):
    """Share all source tokens through a fixed frequency/time reduction across heads."""
    freq = min(4, grid.shape[0])
    pooled = F.adaptive_avg_pool2d(grid.float().permute(2, 0, 1), (freq, TIME_BINS))
    return {"temporal": pooled.permute(2, 1, 0).flatten(1).contiguous().cpu(),
            "global": global_tokens.float().contiguous().cpu()}


class InverseHead(nn.Module):
    def __init__(self, name, temporal_width, global_width, global_count):
        super().__init__()
        self.temporal = nn.Sequential(nn.LayerNorm(temporal_width), nn.Linear(temporal_width, WIDTH))
        self.global_projection = nn.Linear(global_width, WIDTH) if global_count else None
        self.position = nn.Parameter(torch.empty(TIME_BINS + global_count, WIDTH))
        nn.init.normal_(self.position, std=.02)
        self.blocks = nn.ModuleList(HEADS[name]() for _ in range(2))
        self.readout = nn.Sequential(nn.LayerNorm(2 * WIDTH), nn.Linear(2 * WIDTH, 14))

    def forward(self, temporal, global_tokens):
        value = self.temporal(temporal)
        if self.global_projection is not None:
            globals_projected = self.global_projection(global_tokens)
            value = torch.cat((value, globals_projected), dim=1)
        value = value + self.position
        padding = torch.zeros(value.shape[:2], device=value.device, dtype=torch.bool)
        for block in self.blocks:
            value = block(value, padding)
        result = self.readout(torch.cat((value.mean(1), value.amax(1)), dim=-1))
        return {"continuous": result[:, :9].sigmoid(), "categorical": (result[:, 9:12], result[:, 12:])}
