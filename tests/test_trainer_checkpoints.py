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


def _scripted(scores):
    """Подменяет _val заранее заданными метриками по эпохам."""
    from common.model_trainer import METRIC_COLUMNS
    out = []
    for loss, score in scores:
        m = {c: 0.0 for c in METRIC_COLUMNS}
        m['val_loss'] = loss
        m['f1_macro_frequent'] = score
        m['f1_macro'] = score / 2
        out.append(m)
    return out


def _make_trainer(tmp_path, scores):
    trainer = Trainer(_TinyDatasets(), _TinyModel(),
                      lambda pred, y: pred.sum() * 0.0 + 1.0,
                      output_path=str(tmp_path), output_model_name='m',
                      device='cpu', with_metrics=False, epoch_n=len(scores))
    seq = iter(_scripted(scores))
    trainer._val = lambda: next(seq)
    return trainer


def test_best_checkpoint_is_the_published_one(tmp_path):
    # метрика растёт до эпохи 1, потом падает — лучшая эпоха 1
    trainer = _make_trainer(tmp_path, [(1.0, 0.50), (0.9, 0.90), (0.8, 0.30)])
    trainer.train()

    best = torch.load(tmp_path / 'm.pth', map_location='cpu', weights_only=False)
    last = torch.load(tmp_path / 'm_last.pth', map_location='cpu', weights_only=False)

    assert best['config']['f1_macro_frequent'] == pytest.approx(0.90)
    assert best['config']['epoch'] == 1
    assert best['config']['selection_metric'] == 'f1_macro_frequent'
    assert last['config']['f1_macro_frequent'] == pytest.approx(0.30)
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


def test_main_file_exists_even_if_nothing_improved(tmp_path):
    """Публикуется {name}.pth — он должен появиться в любом случае."""
    trainer = _make_trainer(tmp_path, [(1.0, 0.0)])
    trainer.best_score = 1.0          # ни одна эпоха не улучшит метрику
    trainer.train()
    assert (tmp_path / 'm.pth').exists()


def test_resume_checkpoint_is_written_every_epoch_and_survives_a_crash(tmp_path):
    """Обрыв обучения: контрольная точка должна остаться и содержать состояние."""
    trainer = _make_trainer(tmp_path, [(1.0, 0.50), (0.9, 0.90)])
    seq = iter(_scripted([(1.0, 0.50), (0.9, 0.90)]))

    def failing_val():
        try:
            return next(seq)
        except StopIteration:
            raise RuntimeError('обрыв на третьей эпохе')

    trainer._val = failing_val
    with pytest.raises(RuntimeError):
        trainer.train(epoch_n=3)

    resume = tmp_path / 'm_resume.pth'
    assert resume.exists()
    state = torch.load(resume, map_location='cpu', weights_only=False)
    assert state['epoch'] == 1
    assert state['best_score'] == pytest.approx(0.90)
    assert 'optimizer_state_dict' in state and 'model_state_dict' in state


def test_training_continues_from_the_checkpoint(tmp_path):
    trainer = _make_trainer(tmp_path, [(1.0, 0.50), (0.9, 0.90)])
    seq = iter(_scripted([(1.0, 0.50), (0.9, 0.90)]))

    def failing_val():
        try:
            return next(seq)
        except StopIteration:
            raise RuntimeError('обрыв')

    trainer._val = failing_val
    with pytest.raises(RuntimeError):
        trainer.train(epoch_n=3)

    # новый процесс: продолжаем с контрольной точки
    second = _make_trainer(tmp_path, [(0.8, 0.70)])
    second.train(epoch_n=3, resume=True)

    assert second.best_score == pytest.approx(0.90)   # лучшее значение перенеслось
    assert not (tmp_path / 'm_resume.pth').exists()   # дошли до конца — точка убрана


def test_checkpoint_from_another_experiment_fails_loudly(tmp_path):
    trainer = _make_trainer(tmp_path, [(1.0, 0.5)])
    trainer.train()
    torch.save({'model_state_dict': {'fc.weight': torch.zeros(99, 99)},
                'optimizer_state_dict': {}, 'epoch': 5},
               tmp_path / 'm_resume.pth')

    other = _make_trainer(tmp_path, [(1.0, 0.5)])
    with pytest.raises(RuntimeError, match='не подходит'):
        other.train(resume=True)


def test_published_checkpoint_opens_with_default_torch_load(tmp_path):
    """Метрики приходят из sklearn как numpy.float64, а torch.load по
    умолчанию (weights_only=True) читает только простые типы. Файл, который
    уходит в релиз, должен открываться без особых ключей."""
    np = pytest.importorskip("numpy")
    trainer = _make_trainer(tmp_path, [(1.0, 0.5)])
    metrics = _scripted([(1.0, 0.5)])[0]
    metrics['f1_macro'] = np.float64(0.25)
    metrics['f1_macro_frequent'] = np.float64(0.5)
    trainer._val = lambda: metrics
    trainer.train()

    for name in ('m.pth', 'm_last.pth'):
        ckpt = torch.load(tmp_path / name, map_location='cpu')
        assert type(ckpt['config']['f1_macro']) is float
        assert ckpt['config']['f1_macro'] == pytest.approx(0.25)
