"""Метрики валидации: устойчивая версия macro-F1 и разбор по частям речи."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from common.model_trainer import METRIC_COLUMNS, compute_metrics

TAGS = ['<NOTAG>', 'NOUN Nom Masc Sing', 'NOUN Acc Masc Sing', 'VERB Pres Ind 3 Sing']


def test_perfect_predictions():
    labels = [1, 1, 2, 3]
    m = compute_metrics(labels, labels, unique_tags=TAGS, min_support=1)
    assert m['token_acc'] == 1.0
    assert m['upos_acc'] == 1.0
    assert m['f1_macro'] == pytest.approx(1.0)
    assert m['feats_acc_given_upos'] == 1.0


def test_all_columns_present_even_on_empty_input():
    m = compute_metrics([], [], unique_tags=TAGS)
    assert set(METRIC_COLUMNS) <= set(m)


def test_rare_classes_do_not_drag_the_stable_metric():
    """Класс с одним примером обнуляет macro-F1, но не f1_macro_frequent."""
    labels = [1] * 50 + [2] * 50 + [3]
    preds = [1] * 50 + [2] * 50 + [1]          # единственный редкий пример угадан неверно
    m = compute_metrics(labels, preds, unique_tags=TAGS, min_support=20)
    assert m['f1_macro'] < m['f1_macro_frequent']
    assert m['f1_macro_frequent'] == pytest.approx(1.0, abs=0.02)


def test_upos_accuracy_separates_pos_errors_from_feature_errors():
    # эталон NOUN Nom, предсказано NOUN Acc: часть речи верна, признаки нет
    m = compute_metrics([1, 1], [2, 2], unique_tags=TAGS, min_support=1)
    assert m['upos_acc'] == 1.0
    assert m['token_acc'] == 0.0
    assert m['feats_acc_given_upos'] == 0.0

    # эталон NOUN, предсказан VERB: ошибка в части речи
    m = compute_metrics([1], [3], unique_tags=TAGS, min_support=1)
    assert m['upos_acc'] == 0.0


def test_sent_exact_and_loss_are_passed_through():
    m = compute_metrics([1], [1], unique_tags=TAGS, sent_exact=0.25, val_loss=1.5)
    assert m['sent_exact'] == 0.25
    assert m['val_loss'] == 1.5
