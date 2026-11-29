import pytest

torch = pytest.importorskip("torch")

from common.loss import FocalLoss
from common.pos_datasets import INDEX_PAD


def _logits(batch, classes, seq, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, classes, seq, generator=g, requires_grad=True)


def test_padding_positions_do_not_affect_loss():
    """Позиции с INDEX_PAD должны быть полностью исключены из лосса."""
    crit = FocalLoss(gamma=2, ignore_index=INDEX_PAD)
    logits = _logits(2, 5, 4)
    targets = torch.tensor([[1, 2, INDEX_PAD, INDEX_PAD],
                            [3, INDEX_PAD, INDEX_PAD, INDEX_PAD]])
    loss_a = crit(logits, targets)

    # меняем значения логитов ТОЛЬКО в паддинговых позициях — лосс не должен измениться
    logits_b = logits.detach().clone()
    logits_b[0, :, 2:] += 100.0
    logits_b[1, :, 1:] -= 100.0
    loss_b = crit(logits_b.requires_grad_(), targets)

    assert torch.isclose(loss_a, loss_b, atol=1e-6)


def test_all_padding_does_not_divide_by_zero():
    crit = FocalLoss(gamma=2, ignore_index=INDEX_PAD)
    logits = _logits(1, 3, 2)
    targets = torch.full((1, 2), INDEX_PAD)
    loss = crit(logits, targets)
    assert torch.isfinite(loss)


def test_class_weights_change_the_loss_and_gradient_flows():
    """Веса классов должны реально применяться (это и было не подключено)."""
    logits = _logits(2, 4, 3)
    targets = torch.tensor([[0, 1, INDEX_PAD], [2, 3, 1]])

    plain = FocalLoss(gamma=2, ignore_index=INDEX_PAD)(logits, targets)

    weights = torch.tensor([5.0, 1.0, 1.0, 1.0])
    weighted = FocalLoss(gamma=2, ignore_index=INDEX_PAD, weight=weights)(logits, targets)

    assert not torch.isclose(plain, weighted)
    weighted.backward()
    assert torch.isfinite(logits.grad).all()


def test_weights_do_not_read_padding_targets():
    """INDEX_PAD = -100 не должен использоваться как индекс в тензоре весов."""
    crit = FocalLoss(gamma=2, ignore_index=INDEX_PAD, weight=torch.ones(3))
    logits = _logits(1, 3, 3)
    targets = torch.tensor([[2, INDEX_PAD, INDEX_PAD]])
    assert torch.isfinite(crit(logits, targets))
