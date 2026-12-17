import copy

import pytest
import torch
from torch import nn

from obruxo_training.shared_heads import VectorizedHeads


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(5, 4)

    def forward(self, features, optional):
        assert optional is None
        result = self.linear(features)
        return {"value": result[:, 0], "logits": result[:, 1:]}


def objective(output, y):
    mse = (output["value"] - y).square().mean()
    return mse + nn.functional.cross_entropy(output["logits"], y.long())


@pytest.mark.parametrize("count", [1, 4])
def test_shared_updates_match_separate_adamw_steps(count):
    torch.manual_seed(400)
    heads = [Head() for _ in range(count)]
    initial = iter(copy.deepcopy(heads))
    group = VectorizedHeads(lambda: next(initial), count)
    opt = torch.optim.AdamW(group.parameters(), lr=.001)
    separate = [torch.optim.AdamW(head.parameters(), lr=.001) for head in heads]
    for _ in range(3):
        x = torch.randn(16, 5)
        y = torch.randint(0, 3, (16,)).float()
        opt.zero_grad(set_to_none=True)
        losses = torch.vmap(objective, in_dims=(0, None))(group(x, None), y)
        losses.sum().backward()
        for i, (head, other) in enumerate(zip(heads, separate, strict=True)):
            other.zero_grad(set_to_none=True)
            loss = objective(head(x, None), y)
            loss.backward()
            torch.testing.assert_close(losses[i], loss)
            for name, param in head.named_parameters():
                torch.testing.assert_close(group.params[name].grad[i], param.grad)
            other.step()
        opt.step()
        for i, head in enumerate(heads):
            torch.testing.assert_close(group.head_state(i), head.state_dict())


def test_reject_empty_group_and_stateful_buffers():
    with pytest.raises(ValueError, match="one head"):
        VectorizedHeads(Head, 0)
    with pytest.raises(ValueError, match="buffers"):
        VectorizedHeads(lambda: nn.BatchNorm1d(4), 2)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires an Intel XPU")
def test_inverse_head_xpu(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "reports" / "scripts"))
    from issue174_heads import InverseHead

    def factory():
        return InverseHead("MLP", 2048, 0, 0).to("xpu")

    group = VectorizedHeads(factory, 8)
    optimizer = torch.optim.AdamW(group.parameters(), lr=.001)
    features = torch.randn(16, 16, 2048, device="xpu")
    single = factory()
    single.load_state_dict(group.head_state(0))
    result = group(features, None)
    expected = single(features, None)
    torch.testing.assert_close(result["continuous"][0], expected["continuous"], atol=1e-5, rtol=1e-4)
    before = group.params["readout.1.weight"].detach().clone()
    result["continuous"].square().mean(dim=(1, 2)).sum().backward()
    optimizer.step()
    delta = group.params["readout.1.weight"].detach() - before
    assert torch.isfinite(delta).all() and (delta.flatten(1).abs().amax(1) > 0).all()
