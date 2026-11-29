import argparse

import torch

from common.sanskrit_texts import Datasources
from common.loss import FocalLoss
from common.model_trainer import Trainer
from common.models_factory import DEFAULT_TAGGER_MODEL_NAME, load_tagger_model
from common.pos_datasets import INDEX_PAD, PosDataloaders
from pos_taggers import bilstm_pos_tagger
from sanskrit_tagger.pos_tagger import POSTagger, get_device
from sanskrit_tagger.tagger_factory import get_pos_tagger

from auto_push import git_push_results

_train = False
_push = True

test_pos_sentences = [
    'atha kanyā pradāne sa tam eva arthaṁ vicintayan',
    'samāninye ca tat sarvaṁ bhāṇḍaṁ vaivāhikaṁ nṛpaḥ',
    'śrutvā vas tu samagraṃ tad dharma ātmā dharma saṃhitam',
    'sveditaḥ marditaḥ ca eva rañjubhiḥ pariveṣṭitaḥ',
    'ete vo gaṇitā vāsā yatra yatra nivatsyatha',
    'kiṃ kāryaṃ brūta bhavatāṃ bhayaṃ nāśayitāsmi vaḥ',
]
test_pos_sentences_tokenized = [sent.split() for sent in test_pos_sentences]

model_name=DEFAULT_TAGGER_MODEL_NAME

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab_size", type=int, default=58) 
    parser.add_argument("--labels_num", type=int, default=745) 
    parser.add_argument("--max_batches_per_epoch_train", type=int, default=100000)
    parser.add_argument("--max_batches_per_epoch_val", type=int, default=10000)
    parser.add_argument("--epoch_n", type=int, default=500)
    parser.add_argument("--embedding_size", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--model", type=str, default='bilstm') # bilstm, cnn
    parser.add_argument("--full_pos", type=bool, default=True)
    parser.add_argument("--with_metrics", type=bool, default=True)
    parser.add_argument("--max_tokens_per_batch", type=int, default=20000)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--train_tuning", type=bool, default=False)
    parser.add_argument("--resume", action="store_true",
                        help="продолжить с контрольной точки output/{model_name}_resume.pth")
    args = parser.parse_args()
    
    device=get_device(args.device)

    model_name = args.model_name if args.model_name else DEFAULT_TAGGER_MODEL_NAME

    if _train:

        texts = Datasources.get_datasource_list()

        max_tokens_per_batch = args.max_tokens_per_batch if args.max_tokens_per_batch else 1500

        datasets = PosDataloaders(texts, max_tokens=max_tokens_per_batch,dataloader_workers_n=4)

        if args.train_tuning:
            model = load_tagger_model(f'output/{model_name}.pth', device)
            if len(model.char2id) != datasets.vocab_size or len(model.unique_tags) != datasets.labels_num:
                raise ValueError("Размеры словарей данных и предобученной модели не совпадают!")
        else:
            model = bilstm_pos_tagger.get_model(datasets.vocab_size, datasets.labels_num, embedding_size=args.embedding_size,
                                                use_boundary_features=False, use_char_cnn=True)

        trainer = Trainer(datasets, model,
                        FocalLoss(gamma=2, ignore_index=INDEX_PAD, weight=datasets.class_weights), 
                        output_model_name=model_name, 
                        device=args.device,
                        with_metrics=args.with_metrics,
                        lr=5e-4,
                        epoch_n=args.epoch_n,
                        early_stopping_patience=20,
                        max_batches_per_epoch_train=args.max_batches_per_epoch_train,
                        max_batches_per_epoch_val=args.max_batches_per_epoch_val,
                        lr_scheduler_ctor=lambda optim: torch.optim.lr_scheduler.ReduceLROnPlateau(optim, patience=3, factor=0.5, mode='max'))

        trainer.train(resume=args.resume)

        pos_tagger = POSTagger(model, datasets.char2id, datasets.unique_tags)

        release = trainer.release
    else:
        model = load_tagger_model(f'output/{model_name}.pth', device)

        pos_tagger = get_pos_tagger(model)

        release = getattr(model, 'config', {}).get('release', None)

    for sent_tokens, sent_tags in zip(test_pos_sentences_tokenized, pos_tagger(test_pos_sentences)):
        print(' '.join('{}-{}'.format(tok, tag) for tok, tag in zip(sent_tokens, sent_tags)))
        print()
    
    return release
    

if __name__ == "__main__":
    _train = True
    release = main()
    if _push:
        git_push_results(f'output/{model_name}.pth', release=release)