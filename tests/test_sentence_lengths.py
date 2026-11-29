"""Дырка в середине предложения не должна обрезать его хвост."""
import pytest

torch = pytest.importorskip("torch")

from pos_taggers.bilstm_pos_tagger import sentence_lengths


def test_length_is_position_of_last_word():
    mask = torch.tensor([[True, True, True, False]])
    assert sentence_lengths(mask).tolist() == [3]


def test_empty_word_in_the_middle_does_not_shorten_the_sentence():
    # было бы 2 при подсчёте количества слов — хвост предложения отрезался бы,
    # и метки после дырки съехали бы относительно слов
    mask = torch.tensor([[True, False, True, False]])
    assert sentence_lengths(mask).tolist() == [3]


def test_fully_empty_sentence_has_length_one():
    mask = torch.tensor([[False, False, False]])
    assert sentence_lengths(mask).tolist() == [1]


def test_batch_of_different_lengths():
    mask = torch.tensor([[True, True, False, False],
                         [True, False, False, True],
                         [True, True, True, True]])
    assert sentence_lengths(mask).tolist() == [2, 4, 4]


def test_result_is_on_cpu_for_pack_padded_sequence():
    mask = torch.tensor([[True, True]])
    assert sentence_lengths(mask).device.type == 'cpu'
