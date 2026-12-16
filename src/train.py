"""
Обучение любой модели из builders.MODELS — какой именно, сказано в yaml (model_type):

    python src/train.py --config configs/toys/sasrec_w5.yaml
    python src/train.py --config configs/atg/dreamrec_text.yaml

Конфиги лежат по датасетам: configs/<dataset>/<модель>.yaml.

От модели нужно:
    compute_loss(history, target, mask)               -> скаляр
    recommend(history, mask, top_k, num_steps, w_cfg) -> (B, top_k)   (вызывает evaluate())
    config()                                          -> dict параметров, пишется в чекпойнт

fit():
    - сид, данные (шаффл train — через отдельный генератор), модель, Adam или AdamW
      (optimizer.name) + линейный warmup;
    - обучение в bfloat16 autocast с gradient clipping;
    - после каждого шага оптимизатора — post_step() у модулей модели, где он есть (проекция весов
      на допустимое множество, см. models.components.DeltaItemEmbedding);
    - при optimizer.ema_decay — EMA обучаемых весов (класс EMA): валидация, best.pt и тест
      идут по усреднённым весам, а метрики сырых весов пишутся в log_val.csv как raw_*;
    - каждые eval.every_epochs эпох: val loss (вся история → первый ответ, без префиксов истории —
      см. _mean_loss), метрики, строка в log_val.csv,
      best.pt (по eval.select_metric, по умолчанию NDCG@20: метрика основного ретривала, метрика другого
      ретривала с префиксом вроде cosine/Recall@50_new или val_loss — по минимуму; см. selectable_metrics)
      и latest.pt;
    - продолжение с latest.pt, если он есть;
    - финальный тест на best.pt, если в data_dir есть test_data.df.

Сэмплинг на валидации и тесте засевается EVAL_SEED внутри torch.random.fork_rng:
метрики воспроизводимы по одному чекпойнту (и совпадают с пересчётом в ноутбуках),
а поток случайности обучения — шаффл, шум, негативы — при этом не сбрасывается.

Чекпойнты:
    latest.pt — сырые веса + состояние оптимизатора, scheduler и EMA (для продолжения обучения);
    best.pt   — только веса (при EMA — усреднённые), метрики и model_cfg.
"""

from __future__ import annotations

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import csv
import dataclasses
import json
import random
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn

from builders import load_model_config
from config import TrainConfig
from data import build_dataloaders, new_item_mask
from evaluate import _check_retrievals, batch_targets, evaluate, metric_names, retrieval_metric_names

EVAL_SEED = 42
CUDA_MEMORY_FRACTION = 0.85   # доля VRAM под кэш аллокатора PyTorch (см. fit)

# weight_decay у них означает разное:
#   adam  — L2: wd·θ прибавляется к градиенту и нормируется Adam вместе с ним. У редко
#           обновляемых строк эмбеддингов √v мало, и затухание выходит порядка lr за шаг.
#   adamw — развязанное затухание θ ← θ − lr·wd·θ, одинаковое для всех параметров.
OPTIMIZERS = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}


# --------------------------------------------------------------------------- #
# Случайность
# --------------------------------------------------------------------------- #

def set_seed(seed: int) -> None:
    """
    Сиды всех генераторов, влияющих на обучение (инициализация весов, dropout, шум,
    негативы). Шаффл train засевается отдельно — генератором в build_dataloaders.

    Побитовой воспроизводимости это не даёт (atomicAdd в backward nn.Embedding,
    bfloat16 autocast), но делает прогоны сравнимыми.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


@contextmanager
def seeded(seed: int, device: torch.device):
    """Засевает генераторы на время блока и восстанавливает их состояние после."""
    devices = [torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


# --------------------------------------------------------------------------- #
# EMA весов
# --------------------------------------------------------------------------- #

class EMA:
    """
    Экспоненциальное скользящее среднее обучаемых весов — теневые веса θ̄:

        θ̄ ← β_t·θ̄ + (1 − β_t)·θ  после каждого шага оптимизатора,
        β_t = min(decay, (1 + t) / (10 + t)).

    Растущее β_t даёт короткое окно в начале, чтобы в θ̄ не застревала случайная инициализация;
    дальше полураспад вклада старых весов — ln 2 / (1 − decay) шагов. Обучение идёт по θ,
    оценка — по θ̄ внутри applied(). Усредняются только параметры с requires_grad:
    замороженные эмбеддинги и буферы не меняются, их копировать незачем.
    """

    def __init__(self, model: nn.Module, decay: float):
        if not 0.0 < decay < 1.0:
            raise ValueError(f'ema_decay должен быть в (0, 1), получено {decay}')
        self.decay  = decay
        self.step   = 0
        named       = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.names  = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.shadow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self) -> None:
        self.step += 1
        beta = min(self.decay, (1 + self.step) / (10 + self.step))
        for s, p in zip(self.shadow, self.params):
            s.lerp_(p.detach(), 1.0 - beta)

    @contextmanager
    def applied(self):
        """На время блока параметры модели — теневые веса; после блока сырые веса возвращаются."""
        self._swap()
        try:
            yield
        finally:
            self._swap()

    def _swap(self) -> None:
        # Обмен тензорами вместо копирования: без второй копии весов в памяти.
        # Параметры остаются теми же объектами, так что состояние оптимизатора не затрагивается
        for i, p in enumerate(self.params):
            p.data, self.shadow[i] = self.shadow[i], p.data

    def state_dict(self) -> dict:
        return {'decay': self.decay, 'step': self.step, 'shadow': dict(zip(self.names, self.shadow))}

    def load_state_dict(self, state: dict) -> None:
        if set(state['shadow']) != set(self.names):
            raise ValueError('EMA в чекпойнте не совпадает с обучаемыми параметрами модели')
        self.step = state['step']
        for s, name in zip(self.shadow, self.names):
            s.copy_(state['shadow'][name])


def _raw_keys(metric_names: Iterable[str]) -> list[str]:
    """Столбцы log_val.csv с val loss и метриками сырых весов (при EMA)."""
    return ['raw_val_loss'] + [f'raw_{name}' for name in metric_names]


# --------------------------------------------------------------------------- #
# Выбор лучшей эпохи (eval.select_metric)
# --------------------------------------------------------------------------- #

VAL_LOSS = 'val_loss'      # единственный критерий, у которого меньше — лучше


def selectable_metrics(cfg: TrainConfig) -> list[str]:
    """
    Что можно указать в eval.select_metric: метрики основного ретривала (model.retrieval_metric),
    Recall@K других ретривалов из eval.retrieval_metrics с префиксом ('cosine/Recall@50') и val_loss.
    """
    base = metric_names(cfg.eval.top_k, cfg.eval.item_groups)
    return base + retrieval_metric_names(cfg.eval.top_k, cfg.eval.retrieval_metrics) + [VAL_LOSS]


def _is_better(value: float, best: float, metric: str) -> bool:
    return value < best if metric == VAL_LOSS else value > best


def _worst(metric: str) -> float:
    """Начальное «лучшее» значение: первая же валидация его улучшит."""
    return float('inf') if metric == VAL_LOSS else float('-inf')


# --------------------------------------------------------------------------- #
# Логи и чекпойнты
# --------------------------------------------------------------------------- #

class CSVLogger:
    """
    Дописывает строки в CSV; заголовок пишется только в новый файл.

    preamble — строка, которая в новом файле идёт перед заголовком с префиксом '# ' (описание
    прогона). Читать такой лог: pd.read_csv(path, comment='#').
    """

    def __init__(self, path: Path, preamble: str | None = None):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.preamble = preamble
        self._initialized = False

    def _existing_header(self) -> list[str] | None:
        with open(self.path, encoding='utf-8') as f:
            for line in f:
                if not line.startswith('#'):
                    return next(csv.reader([line]))
        return None

    def _rotate_if_columns_changed(self, row: dict) -> None:
        """
        Продолжение прогона с другим набором метрик (поменялся код оценки): старые строки нельзя дописать под
        прежний заголовок. Прежний лог переименовывается в <имя>.<n>.csv, новый начинается со своим заголовком.
        """
        if not self.path.exists():
            return
        header = self._existing_header()
        if header is None or header == list(row.keys()):
            return
        n = 1
        while (old := self.path.with_suffix(f'.{n}{self.path.suffix}')).exists():
            n += 1
        self.path.rename(old)
        print(f'{self.path.name}: набор столбцов изменился — прежний лог сохранён как {old.name}')

    def log(self, row: dict) -> None:
        if not self._initialized:
            self._rotate_if_columns_changed(row)
        write_header = not self._initialized and not self.path.exists()
        with open(self.path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if write_header:
                if self.preamble is not None:
                    f.write(f'# {self.preamble}\n')
                writer.writeheader()
            writer.writerow(row)
        self._initialized = True


def save_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    step: int,
    metrics: dict[str, float],
    model_cfg: dict,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    ema: EMA | None = None,
) -> None:
    """
    Без optimizer — только веса (best.pt); с ним — ещё и состояние для resume (latest.pt).
    Сохраняются текущие параметры модели: внутри ema.applied() это усреднённые веса.
    """
    state = {
        'epoch':       epoch,
        'step':        step,
        'model_state': model.state_dict(),
        'metrics':     metrics,
        'model_cfg':   model_cfg,
        'ema_decay':   ema.decay if ema is not None else None,
    }
    if optimizer is not None:
        state['optimizer_state'] = optimizer.state_dict()
        state['scheduler_state'] = scheduler.state_dict()
        if ema is not None:
            state['ema_state'] = ema.state_dict()
    torch.save(state, path)


def _resume(out_dir: Path, model: nn.Module, optimizer, scheduler, ema: EMA | None,
            device: torch.device, select_metric: str) -> tuple[int, int, float]:
    """Продолжение с latest.pt. Возвращает (эпоха, шаг, лучшее значение select_metric на val)."""
    latest = out_dir / 'latest.pt'
    if not latest.exists():
        return 0, 0, _worst(select_metric)

    ckpt = torch.load(latest, map_location=device)
    # load_state_dict перезаписал бы флаг decoupled_weight_decay из чекпойнта, и Adam
    # молча работал бы как AdamW (или наоборот)
    saved_group = ckpt['optimizer_state']['param_groups'][0]
    current     = optimizer.param_groups[0].get('decoupled_weight_decay')
    if saved_group.get('decoupled_weight_decay', current) != current:
        raise ValueError(f'{latest}: оптимизатор в чекпойнте не совпадает с optimizer.name в конфиге; '
                         f'смените output.run_name или верните прежний оптимизатор')
    # best.pt и метрики прогона считались либо по сырым, либо по усреднённым весам — не смешиваем
    if (ema is not None) != ('ema_state' in ckpt):
        raise ValueError(f'{latest}: EMA {"есть" if "ema_state" in ckpt else "нет"} в чекпойнте, '
                         f'а optimizer.ema_decay={ema.decay if ema is not None else None} в конфиге; '
                         f'смените output.run_name или верните прежнюю настройку')
    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    scheduler.load_state_dict(ckpt['scheduler_state'])
    if ema is not None:
        if ckpt['ema_state']['decay'] != ema.decay:
            print(f'EMA decay меняется с {ckpt["ema_state"]["decay"]} на {ema.decay}')
        ema.load_state_dict(ckpt['ema_state'])

    # Лучшую метрику берём из best.pt — иначе первая же валидация перезапишет best.pt.
    # Если в best.pt её нет (критерий сменили или чекпойнт старый, без val_loss), best.pt будет
    # перезаписан на первой же валидации — по новому критерию
    best = out_dir / 'best.pt'
    best_score = _worst(select_metric)
    if best.exists():
        saved = torch.load(best, map_location='cpu', mmap=True)['metrics']
        if select_metric in saved:
            best_score = saved[select_metric]
        else:
            print(f'В {best} нет {select_metric}: best.pt перезапишется на первой валидации')
    print(f'Resumed from epoch {ckpt["epoch"]}, step {ckpt["step"]}, '
          f'best val {select_metric} {best_score:.4f}')
    return ckpt['epoch'], ckpt['step'], best_score


# --------------------------------------------------------------------------- #
# Обучение
# --------------------------------------------------------------------------- #

def _warmup(warmup_steps: int) -> Callable[[int], float]:
    """Множитель lr: линейный рост за warmup_steps шагов, дальше константа."""
    def lr_lambda(step: int) -> float:
        return step / warmup_steps if step < warmup_steps else 1.0
    return lr_lambda


@contextmanager
def _last_position_only(model: nn.Module):
    """На время блока лосс модели — только по последней позиции (вся история → цель), без префиксов."""
    old = getattr(model, 'train_prefixes', None)
    if old is not None:
        model.train_prefixes = False
    try:
        yield
    finally:
        if old is not None:
            model.train_prefixes = old


@torch.no_grad()
def _mean_loss(model: nn.Module, loader, device: torch.device, use_amp: bool, exclude_seen: bool) -> float:
    """
    Val loss: вся история строки → её первый ответ (первый товар F_u из колонки targets, иначе target),
    одно слагаемое на строку, среднее по строкам. Префиксы истории в него не входят даже при
    train_prefixes: на временном сплите (split_temporal) история val-пользователя — та же, что у него
    в train, и её префиксы — обучающие пары (было 94,5 % слагаемых). exclude_seen — как в метриках:
    ответы, которые есть во входе, пропускаются, берётся первый из оставшихся.
    """
    total, n = 0.0, 0
    with _last_position_only(model):
        for batch in loader:
            history, mask = batch['history'].to(device), batch['mask'].to(device)
            targets = batch_targets(batch, history, exclude_seen)
            if targets.dim() == 1:
                targets = targets[:, None]
            valid = targets >= 0
            rows = valid.any(dim=1)
            if not rows.any():
                continue
            first = targets.gather(1, valid.int().argmax(dim=1, keepdim=True)).squeeze(1)   # первый ответ
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = model.compute_loss(history[rows], first[rows], mask[rows])
            total += loss.item() * int(rows.sum())
            n += int(rows.sum())
    return total / n


def fit(
    cfg: TrainConfig,
    build_model: Callable[[TrainConfig], nn.Module],
) -> dict[str, float]:
    """
    Обучает модель по конфигу и возвращает метрики на test (пустой dict, если test_data.df нет).

    Args:
        cfg:         конфиг (см. config.TrainConfig).
        build_model: cfg -> модель; вызывается после set_seed и создания лоадеров.
    """
    select_metric = cfg.eval.select_metric
    available = selectable_metrics(cfg)
    if select_metric not in available:
        raise ValueError(f'eval.select_metric={select_metric!r} не считается при top_k={list(cfg.eval.top_k)}, '
                         f'item_groups={cfg.eval.item_groups} и retrieval_metrics={list(cfg.eval.retrieval_metrics)}; '
                         f'доступны {available}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        # Потолок кэша аллокатора. На Windows (WDDM) драйвер не даёт OOM, а молча выносит память сверх VRAM
        # в общую ОЗУ: у COSMOS с ce кэш дорастал до 8.7 ГБ при 8 ГБ VRAM (живых тензоров 4.4 ГБ) — эпоха
        # шла вдвое медленнее. С потолком аллокатор, упёршись в него, сначала освобождает кэш и только потом
        # падает с OOM — это случится, лишь если живым тензорам действительно не хватит места.
        torch.cuda.set_per_process_memory_fraction(CUDA_MEMORY_FRACTION)   # текущее устройство
    print(f'Device: {device}, seed: {cfg.seed}')
    set_seed(cfg.seed)   # до создания модели и лоадеров

    out_dir = Path(cfg.output.dir) / cfg.output.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Данные
    # ------------------------------------------------------------------ #
    d = cfg.data
    has_test = (Path(d.data_dir) / 'test_data.df').exists()     # у сплита из двух частей (split_temporal) теста нет
    loaders = build_dataloaders(
        data_dir=d.data_dir, batch_size=d.batch_size, num_workers=d.num_workers,
        seq_len=d.max_seq_len, padding_idx=d.padding_idx, seed=cfg.seed,
        splits=('train', 'val', 'test') if has_test else ('train', 'val'),
    )
    train_loader, val_loader = loaders['train'], loaders['val']

    opt = cfg.optimizer
    steps_per_epoch = len(train_loader)
    n_test = f'{len(loaders["test"].dataset):,}' if has_test else 'нет'
    print(f'Train: {len(train_loader.dataset):,} | Val: {len(val_loader.dataset):,} | Test: {n_test} sequences | '
          f'{steps_per_epoch} steps/epoch × {opt.num_epochs} epochs')
    new_items = new_item_mask(d.data_dir, d.n_items) if cfg.eval.item_groups else None
    if new_items is not None:
        print(f'Новых товаров (нет в train): {int(new_items.sum()):,} из {d.n_items:,}')

    # ------------------------------------------------------------------ #
    # Модель и оптимизатор
    # ------------------------------------------------------------------ #
    model  = build_model(cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f'{type(model).__name__}: trainable {sum(p.numel() for p in params):,}, frozen {n_frozen:,}')
    model_cfg = model.config()      # в чекпойнт, его читают ноутбуки анализа
    if cfg.eval.retrieval_metrics:
        _check_retrievals(model, cfg.eval.retrieval_metrics)    # до обучения, а не на первой валидации
        print(f'Метрики ещё по ретривалам {list(cfg.eval.retrieval_metrics)} (с префиксом); best.pt — по '
              f'{select_metric} с ретривалом {model.retrieval_metric} (model.retrieval_metric)')

    # Первая строка обоих логов — какая модель и как обучалась: весь yaml и итоговый config() модели
    run_info = json.dumps({'model': type(model).__name__,
                           'trainable_params': sum(p.numel() for p in params),
                           'frozen_params': n_frozen,
                           'config': dataclasses.asdict(cfg), 'model_cfg': model_cfg},
                          ensure_ascii=False, default=str)
    print(f'Run: {run_info}')
    train_logger = CSVLogger(out_dir / 'log_train.csv', preamble=run_info)
    val_logger   = CSVLogger(out_dir / 'log_val.csv', preamble=run_info)

    if opt.name not in OPTIMIZERS:
        raise ValueError(f'optimizer.name должен быть одним из {list(OPTIMIZERS)}, получено {opt.name!r}')
    optimizer = OPTIMIZERS[opt.name](params, lr=opt.lr, weight_decay=opt.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=_warmup(opt.warmup_epochs * steps_per_epoch),
    )
    ema = EMA(model, opt.ema_decay) if opt.ema_decay is not None else None
    if ema is not None:
        print(f'EMA: decay {ema.decay}, полураспад {np.log(2) / (1 - ema.decay):.0f} шагов '
              f'(≈{np.log(2) / (1 - ema.decay) / steps_per_epoch:.1f} эпох)')
    ema_weights = ema.applied if ema is not None else nullcontext
    # Модули с ограничениями на веса: post_step() после каждого шага оптимизатора, до EMA
    post_step_modules = [m for m in model.modules() if callable(getattr(m, 'post_step', None))]

    start_epoch, step, best_score = _resume(out_dir, model, optimizer, scheduler, ema, device, select_metric)
    if start_epoch >= opt.num_epochs:
        print(f'Обучение уже завершено ({start_epoch}/{opt.num_epochs} эпох) — только финальный тест')

    use_amp      = device.type == 'cuda'
    grad_clip    = opt.grad_clip if opt.grad_clip is not None else float('inf')
    sample_steps = cfg.eval.num_sample_steps or 1       # SASRec не сэмплирует
    w_cfg        = getattr(cfg.model, 'w_cfg', 0.0)

    def run_val_loss() -> float:
        # Засеян, как и сэмплинг: не расходует поток случайности обучения, поэтому траектория
        # не зависит от того, сколько раз считается val loss (с EMA — дважды)
        with seeded(EVAL_SEED, device):
            return _mean_loss(model, val_loader, device, use_amp, cfg.eval.exclude_seen)

    def run_eval(loader) -> dict[str, float]:
        with seeded(EVAL_SEED, device):
            return evaluate(model=model, dataloader=loader, top_k_values=cfg.eval.top_k,
                            num_sample_steps=sample_steps, w_cfg=w_cfg, device=device,
                            show_progress=True, exclude_seen=cfg.eval.exclude_seen,
                            neighbors_per_sample=cfg.eval.neighbors_per_sample, new_items=new_items,
                            retrieval_metrics=cfg.eval.retrieval_metrics)

    # ------------------------------------------------------------------ #
    # Обучение
    # ------------------------------------------------------------------ #
    t_start = time.time()
    for epoch in range(start_epoch, opt.num_epochs):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            history, mask, target = (batch[k].to(device) for k in ('history', 'mask', 'target'))
            extra = {'rows': batch['row'].to(device)} if getattr(model, 'wants_rows', False) else {}
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = model.compute_loss(history, target, mask, **extra)
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
            optimizer.step()
            for module in post_step_modules:      # проекции после шага (DeltaItemEmbedding)
                module.post_step()
            scheduler.step()
            if ema is not None:
                ema.update()
            step += 1
            epoch_loss += loss.item()

        avg_loss = epoch_loss / steps_per_epoch
        elapsed  = time.time() - t_start
        lr       = scheduler.get_last_lr()[0]
        print(f'Epoch {epoch + 1:4d}/{opt.num_epochs} | loss {avg_loss:.4f} | lr {lr:.2e} | {elapsed:.0f}s')
        train_logger.log({'epoch': epoch + 1, 'step': step, 'loss': round(avg_loss, 6),
                          'lr': round(lr, 8), 'elapsed_s': round(elapsed)})

        if (epoch + 1) % cfg.eval.every_epochs != 0:
            continue

        # ── Валидация ──────────────────────────────────────────────────
        print(f'\n--- Eval after epoch {epoch + 1} ---')
        model.eval()
        raw = {}
        if ema is not None:
            # Сырые веса — для контроля выигрыша/отставания EMA; сиды сэмплинга те же, сравнение парное
            raw_loss, raw_metrics = run_val_loss(), run_eval(val_loader)
            raw = dict(zip(_raw_keys(raw_metrics), [round(raw_loss, 6), *raw_metrics.values()]))
            print(f'Raw weights: val loss {raw_loss:.4f} | {raw_metrics}')

        ckpt = dict(model=model, epoch=epoch + 1, step=step, model_cfg=model_cfg, ema=ema)
        with ema_weights():
            val_loss = run_val_loss()
            metrics  = run_eval(val_loader)
            scored   = {**metrics, VAL_LOSS: val_loss}       # в чекпойнты — вместе с val loss
            if _is_better(scored[select_metric], best_score, select_metric):
                best_score = scored[select_metric]
                save_checkpoint(out_dir / 'best.pt', metrics=scored, **ckpt)
                print(f'New best {select_metric}: {best_score:.4f} — saved best.pt')
        model.train()

        print(f'Val loss: {val_loss:.4f} | {metrics}' + (' (EMA)' if ema is not None else ''))
        val_logger.log({'epoch': epoch + 1, 'step': step, 'val_loss': round(val_loss, 6),
                        **metrics, **raw})
        save_checkpoint(out_dir / 'latest.pt', metrics=scored, **ckpt,
                        optimizer=optimizer, scheduler=scheduler)
        print()

    # ------------------------------------------------------------------ #
    # Финальный тест на best.pt
    # ------------------------------------------------------------------ #
    if not has_test:
        print(f'\nТеста нет ({d.data_dir}/test_data.df) — финальная оценка пропущена.\nDone.')
        return {}
    print('\n--- Final evaluation on test set (best.pt) ---')
    best_path = out_dir / 'best.pt'
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location='cpu', mmap=True)['model_state'])
    model.eval()
    test_metrics = run_eval(loaders['test'])

    print(f'Test: {test_metrics}')
    # Пустые val_loss и raw_*: строка test совпадает по столбцам с заголовком
    raw_empty = dict.fromkeys(_raw_keys(test_metrics), '') if ema is not None else {}
    val_logger.log({'epoch': 'test', 'step': step, 'val_loss': '', **test_metrics, **raw_empty})
    print('\nDone.')
    return test_metrics


def main() -> dict[str, float]:
    """Точка входа: по model_type из yaml берёт модель из builders.MODELS и обучает её."""
    parser = argparse.ArgumentParser(description='Обучение модели по yaml-конфигу.')
    parser.add_argument('--config', required=True, help='configs/<dataset>/<модель>.yaml')
    args = parser.parse_args()

    spec, cfg = load_model_config(args.config)
    return fit(cfg, spec.build)


if __name__ == '__main__':
    main()
