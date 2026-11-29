"""Фиксация сплита и словарный бейзлайн."""
import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")
pd = pytest.importorskip("pandas")

from common.pos_datasets import DynamicLengthGroupedSampler, dictionary_baseline, load_or_make_split


def _df(rows):
    return pd.DataFrame(rows, columns=['form_slp1', 'pos'])


def test_baseline_picks_the_most_frequent_tag_of_the_form():
    train = _df([('gacCati', 'VERB Pres Ind 3 Sing')] * 3
                + [('gacCati', 'NOUN Nom Masc Sing')]
                + [('rAmaH', 'NOUN Nom Masc Sing')] * 5)
    val = _df([('gacCati', 'VERB Pres Ind 3 Sing'), ('rAmaH', 'NOUN Nom Masc Sing')])

    base = dictionary_baseline(train, val)
    assert base['full'] == 1.0
    assert base['oov_share'] == 0.0


def test_baseline_counts_unseen_forms_and_part_of_speech_separately():
    train = _df([('rAmaH', 'NOUN Nom Masc Sing')] * 3)
    # вторая форма в train не встречалась: берётся самый частый тег корпуса,
    # часть речи при этом угадывается, а полная метка — нет
    val = _df([('rAmaH', 'NOUN Nom Masc Sing'), ('vanam', 'NOUN Acc Neut Sing')])

    base = dictionary_baseline(train, val)
    assert base['oov_share'] == pytest.approx(0.5)
    assert base['full'] == pytest.approx(0.5)
    assert base['upos'] == pytest.approx(1.0)


def test_split_is_saved_and_reused(tmp_path):
    path = str(tmp_path / 'split.json')
    sents = [str(i) for i in range(100)]

    train_a, val_a = load_or_make_split(sents, path)
    assert json.load(open(path)).keys() == {'train', 'val'}

    # другой порядок тех же предложений не должен менять разбиение
    train_b, val_b = load_or_make_split(list(reversed(sents)), path)
    assert set(train_a) == set(train_b)
    assert set(val_a) == set(val_b)
    assert not (set(train_a) & set(val_a))


def test_split_without_file_is_not_persisted(tmp_path):
    sents = [str(i) for i in range(10)]
    train, val = load_or_make_split(sents, None)
    assert len(train) + len(val) == 10
    assert not list(tmp_path.iterdir())


class _FakeDataset:
    def __init__(self, sentences, labels):
        self.sentences, self.labels = sentences, labels


def test_duplicates_of_rare_sentences_are_spread_across_batches():
    """Копии размноженного предложения не должны кучей садиться в один батч."""
    rare, common = 'RARE', 'COMMON'
    # 20 обычных предложений одной длины + одно с редким тегом
    sentences = [[[1, 2, 3]] * 4 for _ in range(21)]
    labels = [[common] * 4 for _ in range(20)] + [[rare] * 4]

    sampler = DynamicLengthGroupedSampler(_FakeDataset(sentences, labels),
                                          max_tokens=8, rare_threshold=5,
                                          oversample_factor=8)
    assert sampler.indices.count(20) == 8          # фактор размножения соблюдён

    batches = list(sampler)
    with_rare = [b for b in batches if 20 in b]
    # 8 копий разложены по разным батчам, а не слиплись в один-два
    assert len(with_rare) >= 4
