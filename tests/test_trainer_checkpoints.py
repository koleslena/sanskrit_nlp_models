"""Какой чекпоинт попадает в релиз: лучший или последний."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
nn = torch.nn

from common.model_trainer import Trainer


class _TinyModel(nn.Module):
    """Минимальная заглушка с теми атрибутами, которые Trainer пишет в config."""
    embedding_size, hidden_dim, n_layers = 8, 4, 1
    layer_norm, use_boundary_features, use_char_cnn, cnn_channels = None, False, False, None

    def __init__(self, labels_num=3):
        super().__init__()
        self.fc = nn.Linear(2, labels_num)

    def forward(self, tokens):
        x = tokens.float().mean(dim=-1, keepdim=True).repeat(1, 1, 2)
        return self.fc(x).permute(0, 2, 1)


class _TinyDatasets:
    char2id = {'<PAD>': 0, 'a': 1}
    unique_tags = ['<NOTAG>', 'A', 'B']

    def __init__(self):
        x = torch.ones(2, 3, 4, dtype=torch.long)
        y = torch.ones(2, 3, dtype=torch.long)
        self.train_dataloader = [(x, y)]
        self.val_dataloader = [(x, y)]


def _make_trainer(tmp_path, scripted_val):
    trainer = Trainer(_TinyDatasets(), _TinyModel(),
                      lambda pred, y: pred.sum() * 0.0 + 1.0,
                      output_path=str(tmp_path), output_model_name='m',
                      device='cpu', with_metrics=False, epoch_n=len(scripted_val))
    seq = iter(scripted_val)
    trainer._val = lambda: next(seq)
    return trainer


def test_best_checkpoint_is_the_published_one(tmp_path):
    # f1 растёт до эпохи 1, потом падает — лучшая эпоха 1
    trainer = _make_trainer(tmp_path, [(1.0, 0.50), (0.9, 0.90), (0.8, 0.30)])
    trainer.train()

    best = torch.load(tmp_path / 'm.pth', map_location='cpu', weights_only=False)
    last = torch.load(tmp_path / 'm_last.pth', map_location='cpu', weights_only=False)

    assert best['config']['val_f1'] == pytest.approx(0.90)
    assert best['config']['epoch'] == 1
    assert last['config']['val_f1'] == pytest.approx(0.30)
    assert not (tmp_path / 'm_tmp.pth').exists()


def test_checkpoint_carries_vocab_and_tags(tmp_path):
    trainer = _make_trainer(tmp_path, [(1.0, 0.5)])
    trainer.train()
    ckpt = torch.load(tmp_path / 'm.pth', map_location='cpu', weights_only=False)
    assert ckpt['char2id'] == _TinyDatasets.char2id
    assert ckpt['unique_tags'] == _TinyDatasets.unique_tags


def test_gradient_clipping_is_configured(tmp_path):
    trainer = _make_trainer(tmp_path, [(1.0, 0.5)])
    assert trainer.clip_grad_norm == 1.0
