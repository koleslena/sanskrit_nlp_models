from os.path import join, exists
from os import mkdir, replace, remove
import time
import csv

import numpy as np
import torch
from sklearn.metrics import f1_score
from tqdm import tqdm

from sanskrit_tagger.pos_tagger import get_device, copy_data_to_device

from common.pos_datasets import INDEX_PAD

_log_file_name = 'training_log.csv'

# Порядок колонок в training_log.csv и в метриках валидации
METRIC_COLUMNS = ['val_loss', 'f1_macro', 'f1_macro_frequent',
                  'token_acc', 'upos_acc', 'feats_acc_given_upos', 'sent_exact']


def compute_metrics(labels, preds, unique_tags=None, min_support=20,
                    sent_exact=None, val_loss=None):
    """Набор метрик по собранным предсказаниям валидации.

    f1_macro            — macro-F1 по всем встретившимся классам (шумная:
                          у пятой части классов в валидации меньше одного примера)
    f1_macro_frequent   — macro-F1 только по классам, у которых в эталоне
                          не меньше min_support примеров: устойчивая версия
    token_acc           — доля верно размеченных токенов
    upos_acc            — доля верно угаданных частей речи
    feats_acc_given_upos— доля полностью верных меток среди тех, где часть речи угадана
    """
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    metrics = {c: 0.0 for c in METRIC_COLUMNS}
    if val_loss is not None:
        metrics['val_loss'] = val_loss
    if sent_exact is not None:
        metrics['sent_exact'] = sent_exact
    if labels.size == 0:
        return metrics

    metrics['f1_macro'] = f1_score(labels, preds, average='macro', zero_division=0)

    values, counts = np.unique(labels, return_counts=True)
    frequent = values[counts >= min_support]
    if frequent.size:
        metrics['f1_macro_frequent'] = f1_score(labels, preds, average='macro',
                                                labels=frequent, zero_division=0)

    hit = labels == preds
    metrics['token_acc'] = float(hit.mean())

    if unique_tags is not None:
        upos_of_tag = np.array([str(t).split()[0] if str(t).strip() else str(t)
                                for t in unique_tags])
        upos_hit = upos_of_tag[labels] == upos_of_tag[preds]
        metrics['upos_acc'] = float(upos_hit.mean())
        if upos_hit.any():
            metrics['feats_acc_given_upos'] = float(hit[upos_hit].mean())

    return metrics


def plain(value):
    """numpy-скаляр -> обычное число Python.

    Метрики из sklearn и numpy приходят как numpy.float64. В чекпоинте им
    не место: torch.load с настройками по умолчанию (weights_only=True)
    читает только простые типы и на таком файле падает.
    """
    return value.item() if hasattr(value, 'item') else value


class Trainer:
    def __init__(self, datasets, 
                 model, 
                 criterion, 
                 output_path='output',
                 output_model_name='model', 
                 lr=1e-4, epoch_n=10,
                 device=None, 
                 with_metrics=True,
                 metrics_path='metrics',
                 early_stopping_patience=10, 
                 l2_reg_alpha=0,
                 max_batches_per_epoch_train=10000,
                 max_batches_per_epoch_val=1000,
                 optimizer_ctor=None,
                 lr_scheduler_ctor=None,
                 clip_grad_norm=1.0,
                 selection_metric='f1_macro_frequent',
                 min_support=20):
        
        self.datasets = datasets
        self.model = model
        self.best_score = 0.0
        self.criterion = criterion
        self.output_path = output_path
        self.output_model_name = output_model_name
        self.lr = lr
        self.epoch_n = epoch_n 
        self.early_stopping_patience = early_stopping_patience
        self.l2_reg_alpha = l2_reg_alpha
        self.max_batches_per_epoch_train = max_batches_per_epoch_train
        self.max_batches_per_epoch_val = max_batches_per_epoch_val
        self.optimizer_ctor = optimizer_ctor
        self.lr_scheduler_ctor = lr_scheduler_ctor
        self.with_metrics = with_metrics
        self.metrics_path = metrics_path
        self.clip_grad_norm = clip_grad_norm
        self.release = None
        # По какой метрике выбирается лучшая эпоха, работает early stopping
        # и шагает шедулер. macro-F1 по всем 800+ классам слишком шумная:
        # у пятой части классов в валидации меньше одного примера.
        if selection_metric not in METRIC_COLUMNS:
            raise ValueError(f'selection_metric должна быть одной из {METRIC_COLUMNS}, '
                             f'получено {selection_metric!r}')
        self.selection_metric = selection_metric
        self.min_support = min_support

        if self.with_metrics:
            if not exists(self.metrics_path):
                mkdir(self.metrics_path)
            t = f'{time.time()}'
            self.release = f'{self.output_model_name}_{t}'
            current_path = join(self.metrics_path, f'{self.output_model_name}_metrics_{t}')
            if not exists(current_path):
                mkdir(current_path)
            self.current_path = current_path
            with open(join(self.current_path, _log_file_name), 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['epoch', 'train_loss'] + METRIC_COLUMNS)

        if self.optimizer_ctor is None:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.l2_reg_alpha)
        else:
            self.optimizer = self.optimizer_ctor(self.model.parameters(), lr=self.lr)

        # device
        self.device = get_device(device)
        print("using device: ", self.device)
        self.model.to(self.device)

    def _train_epoch(self, msg_format):

        self.model.train()
        total_train_loss = 0
        total_tokens = 0 # Считаем реальные слова, а не батчи

        bar = tqdm(enumerate(self.datasets.train_dataloader), total=len(self.datasets.train_dataloader))

        for batch_i, (batch_x, batch_y) in bar:
            if batch_i > self.max_batches_per_epoch_train:
                break

            batch_x = copy_data_to_device(batch_x, self.device)
            batch_y = copy_data_to_device(batch_y, self.device)

            # Считаем количество реальных слов в батче (не паддингов)
            non_pad_mask = (batch_y != INDEX_PAD)
            num_tokens = non_pad_mask.sum().item()

            pred = self.model(batch_x)
            loss = self.criterion(pred, batch_y)

            self.model.zero_grad()
            loss.backward()

            # Обрезка градиентов: трёхслойная LSTM без неё склонна к взрывам,
            # в segmenter_trainer это уже сделано
            if self.clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)

            self.optimizer.step()

            # Накапливаем loss взвешенно (пропорционально количеству слов в батче)
            total_train_loss += loss.item() * num_tokens
            total_tokens += num_tokens

            bar.set_description(msg_format.format(loss.item()))

        return total_train_loss / total_tokens if total_tokens > 0 else 0

    def _val(self):
        self.model.eval()
        total_val_loss = 0
        total_tokens = 0

        # Списки для сбора всех предсказаний и ответов по всей валидации
        all_preds = []
        all_labels = []
        sent_exact_n = 0
        sent_total_n = 0

        with torch.no_grad():
            for batch_i, (batch_x, batch_y) in enumerate(self.datasets.val_dataloader):
                if batch_i > self.max_batches_per_epoch_val:
                    break

                batch_x = copy_data_to_device(batch_x, self.device)
                batch_y = copy_data_to_device(batch_y, self.device)

                # Маска для исключения паддинга (индекс 0)
                mask = (batch_y != INDEX_PAD)
                num_tokens = mask.sum().item()

                # pred shape: (Batch, Labels, Seq)
                pred_logits = self.model(batch_x)
                loss = self.criterion(pred_logits, batch_y)

                # Собираем статистику по лоссу
                total_val_loss += loss.item() * num_tokens
                total_tokens += num_tokens

                # Получаем индексы самых вероятных классов: (Batch, Seq)
                pred_classes = torch.argmax(pred_logits, dim=1)
                
                # Точное совпадение всей разметки предложения
                row_ok = ((pred_classes == batch_y) | ~mask).all(dim=1)
                sent_exact_n += int((row_ok & mask.any(dim=1)).sum().item())
                sent_total_n += int(mask.any(dim=1).sum().item())

                # Собираем данные (переводим в CPU и numpy)
                all_preds.extend(pred_classes[mask].cpu().numpy())
                all_labels.extend(batch_y[mask].cpu().numpy())

        # Средний лосс по всем словам
        mean_val_loss = total_val_loss / total_tokens if total_tokens > 0 else 0

        return compute_metrics(all_labels, all_preds,
                               unique_tags=getattr(self.datasets, 'unique_tags', None),
                               min_support=self.min_support,
                               sent_exact=sent_exact_n / sent_total_n if sent_total_n else 0.0,
                               val_loss=mean_val_loss)
        

    def resume_path(self):
        """Контрольная точка обучения: модель, оптимизатор, шедулер, номер эпохи."""
        return join(self.output_path, f'{self.output_model_name}_resume.pth')

    def _save_resume_state(self, epoch, best_epoch_i, lr_scheduler):
        if not exists(self.output_path):
            mkdir(self.output_path)
        state = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'lr_scheduler_state_dict': lr_scheduler.state_dict() if lr_scheduler else None,
            'epoch': epoch,
            'best_score': self.best_score,
            'best_epoch_i': best_epoch_i,
            'selection_metric': self.selection_metric,
        }
        # пишем через временный файл: обрыв во время записи не должен
        # испортить предыдущую контрольную точку
        tmp = self.resume_path() + '.part'
        torch.save(state, tmp)
        replace(tmp, self.resume_path())

    def _load_resume_state(self, lr_scheduler):
        """Возвращает номер эпохи, с которой продолжать."""
        path = self.resume_path()
        if not exists(path):
            print('Контрольной точки нет, обучение с нуля')
            return 0, 0
        state = torch.load(path, map_location=self.device, weights_only=False)
        try:
            self.model.load_state_dict(state['model_state_dict'])
            self.optimizer.load_state_dict(state['optimizer_state_dict'])
        except (RuntimeError, ValueError) as err:
            raise RuntimeError(
                f'Контрольная точка {path} не подходит к этой модели или оптимизатору: {err}\n'
                f'Это чекпоинт другого эксперимента — переименуй или удали его, '
                f'либо запусти обучение без --resume.') from err
        if lr_scheduler is not None and state.get('lr_scheduler_state_dict'):
            lr_scheduler.load_state_dict(state['lr_scheduler_state_dict'])
        self.best_score = state.get('best_score', 0.0)
        start_epoch = state.get('epoch', -1) + 1
        best_epoch_i = state.get('best_epoch_i', 0)
        print(f'Продолжаем с эпохи {start_epoch}: лучшая была {best_epoch_i}, '
              f'{state.get("selection_metric", self.selection_metric)}={self.best_score:.4f}')
        return start_epoch, best_epoch_i

    def train(self, epoch_n=None, save_after_train=True, resume=False):
        if epoch_n is None:
            epoch_n = self.epoch_n

        if self.lr_scheduler_ctor is not None:
            lr_scheduler = self.lr_scheduler_ctor(self.optimizer)
        else:
            lr_scheduler = None
    
        best_epoch_i = 0
        start_epoch = 0
        if resume:
            start_epoch, best_epoch_i = self._load_resume_state(lr_scheduler)
        epoch = start_epoch - 1
        metrics = {c: 0.0 for c in METRIC_COLUMNS}

        if start_epoch >= epoch_n:
            print(f'Контрольная точка уже на эпохе {start_epoch - 1} из {epoch_n} — '
                  f'обучать нечего. Увеличь --epoch_n или удали '
                  f'{self.resume_path()}, чтобы начать заново.')
            return

        baseline = getattr(self.datasets, 'baseline', None)
        if baseline:
            print(f"Словарный бейзлайн на валидации: полная метка "
                  f"{baseline['full']:.4f}, часть речи {baseline['upos']:.4f} "
                  f"(незнакомых форм {baseline['oov_share']:.2%}). Модель должна его обгонять.")
        print(f'Метрика отбора лучшей эпохи: {self.selection_metric}')

        for epoch in range(start_epoch, epoch_n):
            # train
            mean_train_loss = self._train_epoch(f'train {epoch}/{epoch_n} -- loss: {{:3.4f}}')
            print('Среднее значение функции потерь на обучении', mean_train_loss)

            # valuation
            metrics = self._val()
            score = metrics[self.selection_metric]
            print('Валидация: ' + ', '.join(f'{k}={metrics[k]:.4f}' for k in METRIC_COLUMNS))

            if self.with_metrics:
                self._save_metrics(epoch, mean_train_loss, metrics)

            if score > self.best_score:
                best_epoch_i = epoch
                self.best_score = score
                print('Новая лучшая модель!')
                # Лучшая модель пишется сразу под основным именем — именно этот файл
                # уходит в релиз и в torch.hub
                self._save_model_to_file(self.output_path, self.output_model_name,
                                         epoch=epoch, selection_metric=self.selection_metric,
                                         **metrics)
            elif epoch - best_epoch_i > self.early_stopping_patience:
                print('Модель не улучшилась за последние {} эпох, прекращаем обучение'.format(
                    self.early_stopping_patience))
                break

            if lr_scheduler is not None:
                lr_scheduler.step(score)

            # Контрольная точка пишется каждую эпоху, даже если метрика не
            # улучшилась: она нужна, чтобы продолжить после обрыва, а не
            # чтобы хранить лучшую модель
            self._save_resume_state(epoch, best_epoch_i, lr_scheduler)

        if save_after_train:
            self.save_model(epoch=epoch, selection_metric=self.selection_metric, **metrics)

        # Страховка: если ни одна эпоха не улучшила метрику, основного файла нет,
        # а именно его публикует auto_push — сохраняем последнее состояние под ним
        if not exists(join(self.output_path, f'{self.output_model_name}.pth')):
            print('ВНИМАНИЕ: ни одна эпоха не улучшила метрику, под основным именем '
                  'сохранено последнее состояние')
            self._save_model_to_file(self.output_path, self.output_model_name,
                                     epoch=epoch, selection_metric=self.selection_metric,
                                     **metrics)

        # Обучение дошло до конца — контрольная точка больше не нужна и только
        # мешала бы следующему запуску с --resume
        if exists(self.resume_path()):
            remove(self.resume_path())

        print(f'Лучшая эпоха: {best_epoch_i}, {self.selection_metric}='
              f'{self.best_score:.4f} -> {self.output_model_name}.pth')

    def save_model(self, **meta):
        """Сохраняет ПОСЛЕДНЕЕ состояние модели в {output_model_name}_last.pth.

        Лучшая по метрике отбора модель сохраняется во время обучения
        в {output_model_name}.pth — именно она публикуется.
        """
        self._save_model_to_file(self.output_path, f'{self.output_model_name}_last', **meta)

    def _save_model_to_file(self, path, file, **meta):
        if not exists(path):
            mkdir(path)

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "char2id": self.datasets.char2id,
            "unique_tags": self.datasets.unique_tags,
            "config": {
                "emb_dim": self.model.embedding_size,
                "hidden_dim": self.model.hidden_dim,
                "n_layers": self.model.n_layers,
                "layer_norm": self.model.layer_norm != None,
                "use_boundary_features": self.model.use_boundary_features,
                "use_char_cnn": self.model.use_char_cnn,
                "cnn_channels": self.model.cnn_channels,
                'release': self.release,
                **{key: plain(value) for key, value in meta.items()},
            }
        }
        
        torch.save(checkpoint, join(path, f'{file}.pth'))

        print(f'Модель сохранена: {join(path, f"{file}.pth")}')    

    def _save_metrics(self, epoch, train_loss, metrics):
        with open(join(self.current_path, _log_file_name), 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss] + [metrics[c] for c in METRIC_COLUMNS])