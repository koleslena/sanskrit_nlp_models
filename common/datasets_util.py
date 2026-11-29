from os.path import join, exists
import pickle
from os import mkdir

from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from sklearn.model_selection import train_test_split

from common.vocab_util import build_vocabulary, pos_corpus_to_tensor, PAD_TOKEN, UNK_TOKEN
from common.conllu_util import get_files_conllu, read_pos_conllu_file
from common.sanskrit_texts import TEXTS_DIR
# Единственный источник правды для формата метки — common/pos_datasets.
# Здесь была вторая копия get_info со старым форматом, и ноутбуки,
# импортировавшие её отсюда, строили метки иначе, чем обучение.
from common.pos_datasets import get_info  # noqa: F401  (ре-экспорт для ноутбуков)

def get_sent(df, sents_count):
    sents = range(sents_count)
    used_sents = []

    def is_sent_start_samasa(row_id):
        return type(row_id) is tuple and row_id[0] == 1

    def calc(row):
        if row.name == 0:
            used_sents.append(0)
            return sents[0]
        else:
            s = used_sents[len(used_sents) - 1]
            if (row['id'] == 1 and not is_sent_start_samasa(df.loc[row.name - 1, 'id'])) or is_sent_start_samasa(row['id']):
                s += 1
                used_sents.append(s)
            return sents[s]
    
    return df.apply(lambda row: calc(row), axis=1)

def get_sent_for_pos(df, sents_count):
    sents = range(sents_count)
    used_sents = []

    def calc(row):
        if row.name == 0:
            used_sents.append(0)
            return sents[0]
        else:
            s = used_sents[len(used_sents) - 1]
            if row['id'] == 1:
                s += 1
                used_sents.append(s)
            return sents[s]
    
    return df.apply(lambda row: calc(row), axis=1)

def get_split_pos_datasets(all_texts, full_pos=False, data_path=None, **kwargs):

    files = [file for text in all_texts for file in get_files_conllu(f"{data_path if data_path else TEXTS_DIR}/{text}/")]

    df, sentences, all_tokens = read_pos_conllu_file(files)

    sent_count = len(sentences)

    sentences_splited = [' '.join([s['form'] for s in sent if str(s['id']).isdigit()]) for sent in sentences]

    all_tokens_clean = [(token['form'], token['upos'], token['feats']) for token in all_tokens if str(token['id']).isdigit()]

    df_clean = df[df['upos'] != '_']
    df_clean = df_clean.reset_index()

    df_clean['sent'] = get_sent_for_pos(df_clean, sent_count)

    max_sent_len = max(len(sent) for sent in sentences_splited)
    max_origin_token_len = max(len(token[0]) for token in all_tokens_clean)

    char_tokenized = [list(sent) for sent in sentences_splited]

    char2id = build_vocabulary(char_tokenized, min_count=5,
                               pad_word=PAD_TOKEN, unk_word=UNK_TOKEN)

    pos = 'upos'

    if full_pos:
        pos = 'pos'
        df_clean['pos'] = df_clean.apply(lambda row: get_info(row).rstrip(), axis=1)

    unique_tags = ['<NOTAG>'] + sorted(df_clean[pos].value_counts().index)
    label2id = {label: i for i, label in enumerate(unique_tags)}

    inputs, labels = pos_corpus_to_tensor(df_clean[['sent', 'id', 'form', pos]], char2id, label2id, sent_count, max_sent_len, max_origin_token_len,
                                      unk_id=char2id.get(UNK_TOKEN, 0))

    X_train, X_val, y_train, y_val = train_test_split(inputs, labels, test_size=0.2, random_state=42)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    return Datasets(train_dataset, val_dataset, char2id, max_sent_len, max_origin_token_len, unique_tags, **kwargs)

def get_pos_datasets(train_texts, val_texts, full_pos=False, **kwargs):
    train_files = [text for texts in train_texts for text in get_files_conllu(f"{TEXTS_DIR}/{texts}/")]
    val_files = [text for texts in val_texts for text in get_files_conllu(f"{TEXTS_DIR}/{texts}/")]

    train_df, train_sentences, train_all_tokens = read_pos_conllu_file(train_files)
    val_df, val_sentences, _ = read_pos_conllu_file(val_files)

    train_sent_count = len(train_sentences)
    val_sent_count = len(val_sentences)

    train_sentences_splited = [' '.join([s['form'] for s in sent if str(s['id']).isdigit()]) for sent in train_sentences]

    train_all_tokens_clean = [(token['form'], token['upos'], token['feats']) for token in train_all_tokens if str(token['id']).isdigit()]

    df_train_clean = train_df[train_df['upos'] != '_']
    df_val_clean = val_df[val_df['upos'] != '_']
    df_train_clean = df_train_clean.reset_index()
    df_val_clean = df_val_clean.reset_index()

    df_train_clean['sent'] = get_sent_for_pos(df_train_clean, train_sent_count)
    df_val_clean['sent'] = get_sent_for_pos(df_val_clean, val_sent_count)

    max_sent_len = max(len(sent) for sent in train_sentences_splited)
    max_origin_token_len = max(len(token[0]) for token in train_all_tokens_clean)

    train_char_tokenized = [list(sent) for sent in train_sentences_splited]

    char2id = build_vocabulary(train_char_tokenized, min_count=5,
                               pad_word=PAD_TOKEN, unk_word=UNK_TOKEN)

    pos = 'upos'

    if full_pos:
        pos = 'pos'
        df_train_clean['pos'] = df_train_clean.apply(lambda row: get_info(row).rstrip(), axis=1)
        df_val_clean['pos'] = df_val_clean.apply(lambda row: get_info(row).rstrip(), axis=1)

    unique_tags = ['<NOTAG>'] + sorted(df_train_clean[pos].value_counts().index)
    label2id = {label: i for i, label in enumerate(unique_tags)}

    train_inputs, train_labels = pos_corpus_to_tensor(df_train_clean[['sent', 'id', 'form', pos]], char2id, label2id, train_sent_count, max_sent_len, max_origin_token_len,
                                      unk_id=char2id.get(UNK_TOKEN, 0))
    train_dataset = TensorDataset(train_inputs, train_labels)

    val_inputs, val_labels = pos_corpus_to_tensor(df_val_clean[['sent', 'id', 'form', pos]], char2id, label2id, val_sent_count, max_sent_len, max_origin_token_len,
                                      unk_id=char2id.get(UNK_TOKEN, 0))
    val_dataset = TensorDataset(val_inputs, val_labels)

    return Datasets(train_dataset, val_dataset, char2id, max_sent_len, max_origin_token_len, unique_tags, **kwargs)

class Datasets():
    def __init__(self, train_dataset, val_dataset, 
                 char2id,
                 max_sent_len,
                 max_origin_token_len,
                 unique_tags,
                 data_loader=DataLoader,
                 shuffle_train=True,
                 dataloader_workers_n=0,
                 batch_size=64):
        
        self.max_sent_len = max_sent_len
        self.max_origin_token_len = max_origin_token_len
        self.unique_tags = unique_tags
        self.char2id = char2id
        self.vocab_size = len(char2id)
        self.labels_num = len(unique_tags)

        self.train_dataloader = data_loader(train_dataset, batch_size=batch_size, shuffle=shuffle_train,
                                            num_workers=dataloader_workers_n)
        self.val_dataloader = data_loader(val_dataset, batch_size=batch_size, shuffle=False,
                                        num_workers=dataloader_workers_n)
        
    def save_data(self, output_path='output'):
        if not exists(output_path):
            mkdir(output_path)
        with open(join(output_path, f'unique_tags_{self.vocab_size}_{self.labels_num}.dat'), 'wb') as file:
            pickle.dump(self.unique_tags, file)

        with open(join(output_path, f'char2id_{self.vocab_size}_{self.labels_num}.dat'), 'wb') as file:
            pickle.dump(self.char2id, file)
