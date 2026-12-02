"""Обучение морфологического классификатора и публикация модели.

    python -u train_tagger.py --epoch_n 200 --resume

Полный цикл с проверками до и после — в run_train_tagger.sh, порядок
действий — в RETRAINING.md.

Что происходит после обучения. Лучший чекпоинт читается с диска заново и
размечает контрольные предложения: если файл не открывается, публиковать
его нельзя. Потом он уходит в релиз на GitHub вместе с разбиением на
train/val и логом обучения, а в releases.csv появляется строка, по
которой библиотека находит последнюю модель.

Ключи публикации:
  --no_push        ничего не публиковать;
  --release_only   релиз создать, но в releases.csv не записывать:
                   пользователи продолжают получать прежнюю модель.

Если публикация не удалась, скрипт выходит с кодом 2. Модель при этом
остаётся в output/, опубликовать её можно отдельно: python auto_push.py.
"""
import argparse
import os
import sys
import time

import torch

from common.sanskrit_texts import Datasources
from common.loss import FocalLoss
from common.model_trainer import Trainer
from common.models_factory import DEFAULT_TAGGER_MODEL_NAME, load_tagger_model
from common.pos_datasets import INDEX_PAD, PosDataloaders
from pos_taggers import bilstm_pos_tagger
from sanskrit_tagger.pos_tagger import get_device
from sanskrit_tagger.tagger_factory import get_pos_tagger

import auto_push

OUTPUT_DIR = "output"
SPLIT_FILE = os.path.join(OUTPUT_DIR, "split.json")
TRAIN_LOG = "train_log.txt"

#: Старая библиотека сопоставит неизвестный символ нулю (паддингу), а в
#: новом словаре для него есть <UNK>.
LIBRARY_NOTE = ("Словарь символов с <UNK>, метки в виде Ключ=Значение. "
                "Нужна версия sanskrit_tagger новее 0.3.13.")

test_pos_sentences = [
    'atha kanyā pradāne sa tam eva arthaṁ vicintayan',
    'samāninye ca tat sarvaṁ bhāṇḍaṁ vaivāhikaṁ nṛpaḥ',
    'śrutvā vas tu samagraṃ tad dharma ātmā dharma saṃhitam',
    'sveditaḥ marditaḥ ca eva rañjubhiḥ pariveṣṭitaḥ',
    'ete vo gaṇitā vāsā yatra yatra nivatsyatha',
    'kiṃ kāryaṃ brūta bhavatāṃ bhayaṃ nāśayitāsmi vaḥ',
]
test_pos_sentences_tokenized = [sent.split() for sent in test_pos_sentences]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vocab_size", type=int, default=58)
    parser.add_argument("--labels_num", type=int, default=745)
    parser.add_argument("--max_batches_per_epoch_train", type=int,
                        default=100000)
    parser.add_argument("--max_batches_per_epoch_val", type=int,
                        default=10000)
    parser.add_argument("--epoch_n", type=int, default=500)
    parser.add_argument("--embedding_size", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--model", type=str, default='bilstm')  # bilstm, cnn
    parser.add_argument("--full_pos", type=bool, default=True)
    parser.add_argument("--with_metrics", type=bool, default=True)
    parser.add_argument("--max_tokens_per_batch", type=int, default=20000)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--train_tuning", type=bool, default=False)
    parser.add_argument("--resume", action="store_true",
                        help="продолжить с контрольной точки "
                             "output/{model_name}_resume.pth; если её нет, "
                             "обучение начнётся с нуля")
    parser.add_argument("--no_push", action="store_true",
                        help="не публиковать модель")
    parser.add_argument("--release_only", action="store_true",
                        help="создать релиз, но не записывать модель в "
                             "releases.csv")
    return parser.parse_args(argv)


def train(args, model_name, device):
    """Обучает модель. Возвращает тренер: в нём имя релиза и лучший счёт."""
    texts = Datasources.get_datasource_list()
    max_tokens = args.max_tokens_per_batch or 1500
    datasets = PosDataloaders(texts, max_tokens=max_tokens,
                              dataloader_workers_n=4)

    if args.train_tuning:
        model = load_tagger_model(f'{OUTPUT_DIR}/{model_name}.pth', device)
        if (len(model.char2id) != datasets.vocab_size
                or len(model.unique_tags) != datasets.labels_num):
            raise ValueError("Размеры словарей данных и предобученной "
                             "модели не совпадают!")
    else:
        model = bilstm_pos_tagger.get_model(
            datasets.vocab_size, datasets.labels_num,
            embedding_size=args.embedding_size,
            use_boundary_features=False, use_char_cnn=True)

    def scheduler(optim):
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, patience=3, factor=0.5, mode='max')

    trainer = Trainer(
        datasets, model,
        FocalLoss(gamma=2, ignore_index=INDEX_PAD,
                  weight=datasets.class_weights),
        output_model_name=model_name,
        device=args.device,
        with_metrics=args.with_metrics,
        lr=5e-4,
        epoch_n=args.epoch_n,
        early_stopping_patience=20,
        max_batches_per_epoch_train=args.max_batches_per_epoch_train,
        max_batches_per_epoch_val=args.max_batches_per_epoch_val,
        lr_scheduler_ctor=scheduler)
    trainer.train(resume=args.resume)
    return trainer


def show_examples(model_path, device):
    """Читает чекпоинт с диска и размечает контрольные предложения.

    Заодно это проверка, что файл, который уйдёт в релиз, открывается.
    Возвращает модель.
    """
    model = load_tagger_model(model_path, device)
    pos_tagger = get_pos_tagger(model)
    tagged = pos_tagger(test_pos_sentences)
    for sent_tokens, sent_tags in zip(test_pos_sentences_tokenized, tagged):
        print(' '.join(f'{tok}-{tag}'
                       for tok, tag in zip(sent_tokens, sent_tags)))
        print()
    return model


def fresh_log(started, path=TRAIN_LOG):
    """Лог обучения, если его писал этот запуск.

    В репозитории лежит train_log.txt от давнего прогона; прикладывать к
    новому релизу чужой лог нельзя.
    """
    if os.path.isfile(path) and os.path.getmtime(path) >= started:
        return path
    return None


def release_notes(trainer):
    if trainer is None or not trainer.best_score:
        return LIBRARY_NOTE
    return (f"{trainer.selection_metric} на валидации: "
            f"{trainer.best_score:.4f}. {LIBRARY_NOTE}")


def main(argv=None, do_train=False):
    """do_train=False — только загрузить готовую модель и показать разметку
    (так main вызывается из ноутбуков)."""
    args = parse_args(argv)
    started = time.time()
    device = get_device(args.device)
    model_name = args.model_name or DEFAULT_TAGGER_MODEL_NAME
    model_path = f'{OUTPUT_DIR}/{model_name}.pth'

    trainer = train(args, model_name, device) if do_train else None

    model = show_examples(model_path, device)
    if trainer is not None and trainer.release:
        release = trainer.release
    else:
        release = getattr(model, 'config', {}).get('release', None)

    if not do_train or args.no_push:
        return release

    try:
        auto_push.publish(model_path, release,
                          to_latest=not args.release_only,
                          extra_assets=[SPLIT_FILE, fresh_log(started)],
                          notes=release_notes(trainer))
    except auto_push.PublishError as error:
        print(f"ОШИБКА ПУБЛИКАЦИИ: {error}")
        print(f"Модель лежит в {model_path}. Опубликовать отдельно:")
        print(f"    python auto_push.py {model_path} --release {release} "
              f"--asset {SPLIT_FILE}")
        sys.exit(2)
    return release


if __name__ == "__main__":
    main(do_train=True)
