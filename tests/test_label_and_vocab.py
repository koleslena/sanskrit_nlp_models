"""Формат метки и словарь символов."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from common.pos_datasets import PAD_TOKEN, UNK_TOKEN, get_info
from common.vocab_util import build_vocabulary


def test_feature_order_in_the_file_does_not_create_new_classes():
    """Одна и та же грамматика записана в conllu в разном порядке."""
    noun_like = get_info({'upos': 'VERB',
                          'feats': {'Tense': 'Past', 'Mood': 'Ind', 'Person': '3', 'Number': 'Sing'}})
    other_order = get_info({'upos': 'VERB',
                            'feats': {'Ind': 'x'} and {'Mood': 'Ind', 'Number': 'Sing',
                                                       'Person': '3', 'Tense': 'Past'}})
    assert noun_like == other_order
    assert noun_like == 'VERB Mood=Ind Number=Sing Person=3 Tense=Past'


def test_label_keeps_feature_names():
    label = get_info({'upos': 'NOUN', 'feats': {'Case': 'Nom', 'Gender': 'Masc', 'Number': 'Sing'}})
    assert label == 'NOUN Case=Nom Gender=Masc Number=Sing'


def test_label_without_features():
    assert get_info({'upos': 'ADV', 'feats': None}) == 'ADV'
    assert get_info({'upos': 'CONJ', 'feats': float('nan')}) == 'CONJ'


def test_unknown_character_does_not_become_padding():
    texts = [list('rAmaH'), list('rAmaH'), list('rAmaH'), list('vanam'), list('vanam'), list('vanam')]
    vocab = build_vocabulary(texts, min_count=3, pad_word=PAD_TOKEN, unk_word=UNK_TOKEN)

    assert vocab[PAD_TOKEN] == 0
    assert vocab[UNK_TOKEN] == 1
    # неизвестный символ уходит в <UNK>, а не в паддинг
    assert vocab.get('Z', vocab[UNK_TOKEN]) != vocab[PAD_TOKEN]
    assert set('rAmaHvn') <= set(vocab)


def test_vocabulary_without_unk_keeps_old_layout():
    texts = [list('aaa')] * 3
    vocab = build_vocabulary(texts, min_count=1, pad_word=PAD_TOKEN)
    assert vocab[PAD_TOKEN] == 0
    assert UNK_TOKEN not in vocab
