import os
from os.path import join, exists, dirname
import json
import pickle
from os import mkdir, makedirs
import random
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import Sampler

import numpy as np
from sklearn.model_selection import train_test_split

from common.conllu_util import get_files_conllu, read_pos_conllu_file
from common.vocab_util import build_vocabulary
from common.sanskrit_texts import TEXTS_DIR

INDEX_PAD = -100
PAD_TOKEN = '<PAD>'
UNK_TOKEN = '<UNK>'

class PosSanskritDataset(Dataset):
    def __init__(self, df_data, char2id, label2id, unk_id=0):
        # Группируем данные по предложениям (sent_id)
        # Каждое предложение — это список списков (слова из букв)
        grouped = df_data.groupby('sent_id')
        self.sentences = []
        self.labels = []
        
        for name, group in grouped:
            # Превращаем слова в списки ID букв
            sent_chars = [[char2id.get(c, unk_id) for c in form] for form in group['form_slp1']]
            sent_labels = [label2id.get(l, 0) for l in group['pos']]

            # Проверяем, что в предложении есть хотя бы одно непустое слово
            if any(len(w) > 0 for w in sent_chars):
                self.sentences.append(sent_chars)
                self.labels.append(sent_labels)

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        return self.sentences[idx], self.labels[idx]


def pos_collate_fn(batch):
    # batch — это список кортежей [(sent, labels), ...]
    sentences, labels = zip(*batch)
    
    # 1. Считаем макс. длины в ЭТОМ батче
    batch_max_sent_len = max(len(s) for s in sentences)
    batch_max_token_len = max(max(len(w) for w in s) for s in sentences)
    
    # 2. Формируем тензоры
    # Наполняем нулями (паддинг)
    inputs = torch.zeros((len(batch), batch_max_sent_len, batch_max_token_len), dtype=torch.long)
    targets = torch.full((len(batch), batch_max_sent_len), INDEX_PAD, dtype=torch.long)
    
    
    for i, (sent, label_seq) in enumerate(zip(sentences, labels)):
        targets[i, :len(label_seq)] = torch.tensor(label_seq)
        for j, word in enumerate(sent):
            inputs[i, j, :len(word)] = torch.tensor(word)
            
    return inputs, targets

class DynamicLengthGroupedSampler(Sampler):
    def __init__(self, dataset, max_tokens, rare_threshold=10, oversample_factor=3):
        self.dataset = dataset
        self.max_tokens = max_tokens
        # Считаем длины (кол-во слов) каждого предложения
        self.lengths = [len(s) for s in dataset.sentences]
        # 2. Считаем глобальные частоты классов именно в этом датасете
        all_labels = [lbl for label_seq in dataset.labels for lbl in label_seq]
        class_counts = Counter(all_labels)
        
        # 3. Формируем расширенный список индексов
        expanded_indices = []
        for idx, label_seq in enumerate(dataset.labels):
            expanded_indices.append(idx)
            
            # Проверяем, есть ли в текущем предложении хоть один редкий тег
            # (но игнорируем <NOTAG>, если у него id=0)
            has_rare_class = any(class_counts[lbl] < rare_threshold for lbl in label_seq if lbl != 0)
            
            if has_rare_class:
                # Добавляем дубликаты этого предложения
                expanded_indices.extend([idx] * (oversample_factor - 1))
        
        # 4. Сортируем по длине — так в батче оказываются предложения схожей
        # длины и меньше паддинга. Но внутри одной длины порядок случайный:
        # иначе все копии размноженного редкого предложения попадают в один
        # батч, и батч вырождается в несколько одинаковых примеров.
        self.indices = sorted(expanded_indices,
                              key=lambda x: (self.lengths[x], random.random()))

    def __iter__(self):
        batch = []
        current_batch_tokens = 0
        
        for idx in self.indices:
            sent_len = self.lengths[idx]
            
            # Если добавление этого предложения превысит лимит токенов в батче
            if current_batch_tokens + sent_len > self.max_tokens and batch:
                yield batch
                batch = []
                current_batch_tokens = 0
            
            batch.append(idx)
            current_batch_tokens += sent_len
            
        if batch:
            yield batch

    def __len__(self):
        # Примерная оценка кол-ва батчей
        return sum(self.lengths) // self.max_tokens

def get_info(row):
    """Метка = часть речи плюс грамматические признаки Ключ=Значение по алфавиту.

    Раньше склеивались только ЗНАЧЕНИЯ и в том порядке, в каком они лежат в
    conllu. Порядок в DCS не выдержан (у имён Case|Gender|Number, у глаголов
    Tense|Mood|Person|Number), поэтому одна и та же грамматика попадала в
    разные классы: 'VERB Past Ind 3 Sing' (33977 примеров) и
    'VERB Ind Sing 3 Past' (242) — это один разбор. Таких лишних классов было
    35 из 806, и каждый из них ещё и считался редким.
    """
    feats = row['feats']
    # conllu отдаёт словарь или None, pandas может подсунуть NaN:
    # проверяем по наличию интерфейса, а не по конкретному типу
    if not hasattr(feats, 'items'):
        feats = {}
    return ' '.join([row['upos']] + [f'{k}={feats[k]}' for k in sorted(feats)])


def load_or_make_split(unique_sents, split_path=None, test_size=0.2, seed=42):
    """Разбиение по предложениям, зафиксированное на диске.

    Без файла разбиение зависит от порядка чтения файлов корпуса: другой порядок
    файлов — другой train/val, и метрики двух запусков несравнимы.
    """
    unique_sents = [str(s) for s in unique_sents]
    available = set(unique_sents)

    if split_path and exists(split_path):
        with open(split_path, encoding='utf-8') as f:
            saved = json.load(f)
        train_sents = [s for s in saved.get('train', []) if s in available]
        val_sents = [s for s in saved.get('val', []) if s in available]
        lost = (len(saved.get('train', [])) + len(saved.get('val', []))
                - len(train_sents) - len(val_sents))
        new = available - set(train_sents) - set(val_sents)
        if lost or new:
            print(f'ВНИМАНИЕ: сохранённый сплит {split_path} не совпадает с данными: '
                  f'исчезло предложений {lost}, новых {len(new)} '
                  f'(новые не попадут ни в train, ни в val)')
        print(f'Сплит загружен из {split_path}: train {len(train_sents)}, val {len(val_sents)}')
        return train_sents, val_sents

    train_sents, val_sents = train_test_split(unique_sents, test_size=test_size,
                                              random_state=seed)
    if split_path:
        folder = dirname(split_path)
        if folder and not exists(folder):
            makedirs(folder, exist_ok=True)
        with open(split_path, 'w', encoding='utf-8') as f:
            json.dump({'train': list(train_sents), 'val': list(val_sents)}, f)
        print(f'Сплит сохранён в {split_path}: train {len(train_sents)}, val {len(val_sents)}')
    return train_sents, val_sents


def dictionary_baseline(df_train, df_val, form_col='form_slp1', tag_col='pos'):
    """Самый частый тег словоформы из train — нижняя планка для модели.

    Если сеть не обгоняет этот словарь, она не нужна.
    """
    empty = {'full': 0.0, 'upos': 0.0, 'oov_share': 0.0}
    if len(df_val) == 0 or len(df_train) == 0:
        return empty

    counts = df_train.groupby([form_col, tag_col]).size().rename('n').reset_index()
    best_tag = counts.sort_values('n').groupby(form_col)[tag_col].last().to_dict()
    fallback = df_train[tag_col].value_counts().idxmax()

    def to_upos(arr):
        return np.array([str(t).split()[0] if str(t).strip() else str(t) for t in arr])

    gold = df_val[tag_col].astype(str).values
    forms = df_val[form_col].tolist()
    pred = np.array([str(best_tag.get(f, fallback)) for f in forms])
    known = np.array([f in best_tag for f in forms])

    return {
        'full': float((pred == gold).mean()),
        'upos': float((to_upos(pred) == to_upos(gold)).mean()),
        'oov_share': float((~known).mean()),
    }


class PosDataloaders():
    def __init__(self, 
                 text_files, 
                 max_tokens=800,
                 dataloader_workers_n=0,
                 save_data=False,
                 split_path='output/split.json'):
        
        files = [file for text in text_files for file in get_files_conllu(f"{TEXTS_DIR}/{text}/")]

        df, sentences = read_pos_conllu_file(files)

        # Фильтруем: UPOS не равен '_' И FORM не равна '_'
        df_clean = df[(df['upos'] != '_') & (df['form'] != '_')].copy()

        # Оставляем только те строки, где форма слова реально содержит символы
        df_clean = df_clean[df_clean['form'].str.strip().str.len() > 0].copy()
        df_clean = df_clean.reset_index()

        char_tokenized = [list(token) for sent in sentences for token in sent.split()]
        self.char2id = build_vocabulary(char_tokenized, pad_word=PAD_TOKEN, unk_word=UNK_TOKEN)
        self.unk_id = self.char2id[UNK_TOKEN]

        df_clean['pos'] = df_clean.apply(lambda row: get_info(row).rstrip(), axis=1)

        self.unique_tags = ['<NOTAG>'] + sorted(df_clean['pos'].value_counts().index)
        label2id = {label: i for i, label in enumerate(self.unique_tags)}

        self.vocab_size = len(self.char2id)
        self.labels_num = len(self.unique_tags)

        df_clean['sent_id'] = df_clean['sent_id'].astype(str)
        unique_sents = df_clean['sent_id'].unique()
        train_sents, val_sents = load_or_make_split(unique_sents, split_path)

        df_train = df_clean[df_clean['sent_id'].isin(set(train_sents))]
        df_val = df_clean[df_clean['sent_id'].isin(set(val_sents))]

        # Нижняя планка: словарь «самый частый тег словоформы»
        self.baseline = dictionary_baseline(df_train, df_val)
        print(f"Словарный бейзлайн на валидации: полная метка {self.baseline['full']:.4f}, "
              f"часть речи {self.baseline['upos']:.4f}, "
              f"незнакомых форм {self.baseline['oov_share']:.2%}")

        # Считаем частоты для каждого тега, который есть в df_train
        train_counts = df_train['pos'].value_counts()

        # Создаем массив весов размером с количество классов
        weights = np.ones(self.labels_num, dtype=np.float32)

        # Константа сглаживания (чем она больше, тем ближе веса к 1.0)
        # 1.5 или 2.0 — идеальный баланс для 807 классов
        C = 1.5

        for label, idx in label2id.items():
            if label == '<NOTAG>':
                weights[idx] = 1.0
                continue
                
            if label in train_counts:
                count = train_counts[label]
                # Мягкое логарифмическое сглаживание
                weights[idx] = 1.0 / np.sqrt(count)
            else:
                # Для экстремально редких тегов, которых вообще нет в трейне
                weights[idx] = 1.0 / np.sqrt(1)

        # Нормализуем веса, чтобы среднее было около 1.0
        weights = weights / np.mean(weights)
        self.class_weights = torch.FloatTensor(weights)

        # Создаем датасеты
        train_ds = PosSanskritDataset(df_train, self.char2id, label2id, unk_id=self.unk_id)
        val_ds = PosSanskritDataset(df_val, self.char2id, label2id, unk_id=self.unk_id)

        # Создаем список батчей через сэмплер
        # При пороге 200 и факторе 50 размноженные 4% предложений занимали
        # 71% эпохи и каждое проходило через модель 50 раз — отсюда train_loss
        # порядка 1e-4 при val_loss 1e-2. Плюс теперь работает взвешивание
        # классов в FocalLoss, так что агрессивный оверсэмплинг не нужен.
        train_sampler = DynamicLengthGroupedSampler(
            train_ds, 
            max_tokens=max_tokens, 
            rare_threshold=50, 
            oversample_factor=8
        )
        train_list_of_batches = list(train_sampler)
        random.shuffle(train_list_of_batches)

        # DataLoader
        self.train_dataloader = DataLoader(
            train_ds, 
            batch_sampler=train_list_of_batches, 
            collate_fn=pos_collate_fn,
            num_workers=dataloader_workers_n
        )

        val_sampler = DynamicLengthGroupedSampler(
            val_ds, 
            max_tokens=max_tokens, 
            rare_threshold=0, 
            oversample_factor=1
        )
        val_list_of_batches = list(val_sampler)

        self.val_dataloader = DataLoader(
            val_ds, 
            batch_sampler=val_list_of_batches,
            shuffle=False,
            collate_fn=pos_collate_fn,
            num_workers=dataloader_workers_n
        )

        if save_data:
            self.save_data()

    def save_data(self, output_path='output'):
        if not exists(output_path):
            mkdir(output_path)
        with open(join(output_path, f'unique_tags_{self.vocab_size}_{self.labels_num}.dat'), 'wb') as file:
            pickle.dump(self.unique_tags, file)

        with open(join(output_path, f'char2id_{self.vocab_size}_{self.labels_num}.dat'), 'wb') as file:
            pickle.dump(self.char2id, file)