"""
Реестр моделей: параметры секции model в yaml и сборка модели по конфигу.

Тип модели задаётся в yaml ключом model_type верхнего уровня, по нему из MODELS
берётся класс конфига и функция сборки. Реестр общий для обучения (training.py)
и для оценки чекпойнтов (evaluate.py), так что конфиг самодостаточен: по одному
yaml и обучение, и оценка собирают одну и ту же модель.

Добавление модели: dataclass с её параметрами, класс конфига, build_* и строка в MODELS.
"""

from __future__ import annotations

import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # до импорта torch

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch.nn as nn
import yaml

from config import TextDataConfig, TrainConfig, load_config
from data import load_item_embeddings, load_sasrec_item_embeddings, new_item_mask, shuffle_item_embeddings
from models.components import DeltaItemEmbedding, ItemEmbedding
from models.cosmos import DreamRecCosmos
from models.diffurec import DiffuRec
from models.dreamrec import DreamRec, DreamRecAlphaFuse, DreamRecFMText, DreamRecText
from models.sasrec import SASRec, SASRecAlphaFuse


def _text_embeddings(data: TextDataConfig) -> np.ndarray:
    """Сырые текстовые эмбеддинги товаров; при shuffle_embeddings_seed — с перемешанными строками."""
    emb = load_item_embeddings(data.emb_path)
    print(f'Item embeddings: {emb.shape}')
    if data.shuffle_embeddings_seed is not None:
        emb = shuffle_item_embeddings(emb, data.shuffle_embeddings_seed)
        print(f'Item embeddings перемешаны (seed {data.shuffle_embeddings_seed}): семантика оторвана от товаров')
    return emb


def _tag_shuffle(model: nn.Module, data: TextDataConfig) -> nn.Module:
    """Помечает перемешивание в model_cfg чекпойнта (через items.info), чтобы прогоны различались."""
    if data.shuffle_embeddings_seed is not None:
        model.items.info['shuffle_embeddings_seed'] = data.shuffle_embeddings_seed
    return model


# --------------------------------------------------------------------------- #
# SASRec — baseline без генеративной части
# --------------------------------------------------------------------------- #

@dataclass
class SASRecModelConfig:
    d_model:     int
    n_heads:     int
    n_layers:    int
    d_ff:        int
    dropout:     float
    tie_weights: bool
    loss:        str
    neg_ratio:   int
    temperature: float
    retrieval_metric: str         # cosine, dot
    train_prefixes: bool = False  # true — лосс на каждой позиции (оригинальный SASRec) за один forward
    loss_metric: str = 'cosine'   # сходство в лоссе: cosine, dot
    freeze_items: bool = False    # true — эмбеддинги товаров остаются случайными N(0, 0.02), не обучаются
    target_window: int = 1        # W: сколько следующих товаров правильны; > 1 требует train_prefixes и loss: ce
    train_items_only: bool = False   # true — в softmax лосса только товары из train (см. SASRec.loss_items)
    rank_train_items_only: bool = False   # true — и выдача только среди товаров из train (требует train_items_only)


@dataclass
class SASRecConfig(TrainConfig):
    model: SASRecModelConfig


def _loss_items(cfg: TrainConfig):
    """Маска товаров из train для softmax лосса SASRec при model.train_items_only, иначе None."""
    if not cfg.model.train_items_only:
        return None
    mask = ~new_item_mask(cfg.data.data_dir, cfg.data.n_items)
    print(f'Softmax лосса — только товары из train: {int(mask.sum()):,} из {cfg.data.n_items:,}')
    return mask


def build_sasrec(cfg: SASRecConfig) -> SASRec:
    m = cfg.model
    return SASRec(
        n_items=cfg.data.n_items,
        padding_idx=cfg.data.padding_idx,
        d_model=m.d_model,
        n_heads=m.n_heads,
        n_layers=m.n_layers,
        d_ff=m.d_ff,
        dropout=m.dropout,
        max_seq_len=cfg.data.max_seq_len,
        tie_weights=m.tie_weights,
        loss=m.loss,
        neg_ratio=m.neg_ratio,
        temperature=m.temperature,
        loss_metric=m.loss_metric,
        retrieval_metric=m.retrieval_metric,
        train_prefixes=m.train_prefixes,
        freeze_items=m.freeze_items,
        target_window=m.target_window,
        loss_items=_loss_items(cfg),
        rank_loss_items_only=m.rank_train_items_only,
    )


# --------------------------------------------------------------------------- #
# SASRecAlphaFuse — SASRec на эмбеддингах AlphaFuse
# --------------------------------------------------------------------------- #

@dataclass
class SASRecAlphaFuseModelConfig:
    d_model:     int              # = n_components PCA семантики
    null_dim:    int | None       # ровно одно из null_dim / null_thres
    null_thres:  float | None     # порог на собственные значения ковариации сырых TEM
    fusion:      str              # add — ID прибавляется к null-координатам; replace — заменяет их
    id_init:     str              # normal, zeros
    n_heads:     int
    n_layers:    int
    d_ff:        int
    dropout:     float
    loss:        str
    neg_ratio:   int
    temperature: float
    retrieval_metric: str         # cosine, dot
    train_prefixes: bool = False  # true — лосс на каждой позиции (оригинальный SASRec) за один forward
    loss_metric: str = 'cosine'   # сходство в лоссе: cosine, dot


@dataclass
class SASRecAlphaFuseConfig(TrainConfig):
    data:  TextDataConfig
    model: SASRecAlphaFuseModelConfig


def build_sasrec_alphafuse(cfg: SASRecAlphaFuseConfig) -> SASRecAlphaFuse:
    m = cfg.model
    emb_raw = _text_embeddings(cfg.data)
    return _tag_shuffle(SASRecAlphaFuse(
        item_embeddings_raw=emb_raw,
        padding_idx=cfg.data.padding_idx,
        d_model=m.d_model,
        null_dim=m.null_dim,
        null_thres=m.null_thres,
        fusion=m.fusion,
        id_init=m.id_init,
        whitening_cache=cfg.data.whitening_cache,
        n_heads=m.n_heads,
        n_layers=m.n_layers,
        d_ff=m.d_ff,
        dropout=m.dropout,
        max_seq_len=cfg.data.max_seq_len,
        loss=m.loss,
        neg_ratio=m.neg_ratio,
        temperature=m.temperature,
        loss_metric=m.loss_metric,
        retrieval_metric=m.retrieval_metric,
        train_prefixes=m.train_prefixes,
    ), cfg.data)


def _loss_kwargs(m) -> dict:
    """Параметры лосса генеративных моделей (models.dreamrec.GenerativeRecommender)."""
    return dict(loss=m.loss, loss_metric=m.loss_metric, neg_ratio=m.neg_ratio,
                temperature=m.temperature)


# --------------------------------------------------------------------------- #
# DreamRec —эмбеддинги товаров (ID) обучаются с нуля, процесс DDPM
# --------------------------------------------------------------------------- #

@dataclass
class DreamRecModelConfig:
    d_emb:            int
    n_heads:          int
    d_ff:             int
    dropout:          float
    T:                int
    beta_schedule:    str      # exp, linear, cosine
    p_uncond:         float
    w_cfg:            float
    retrieval_metric: str      # cosine, dot, l2
    train_prefixes:   bool = False   # true — лосс на каждом префиксе истории за один проход
    loss:             str = 'mse'    # mse — регрессия процесса; infonce — x̂_0 против таргета и негативов
    loss_metric:      str = 'dot'    # сходство в infonce: dot, cosine
    neg_ratio:        int = 64       # негативов на позитив (infonce)
    temperature:      float = 1.0    # логиты infonce = сходство / temperature
    n_layers:         int = 1        # число SASRec-блоков в энкодере истории
    freeze_items:     bool = False   # true — эмбеддинги товаров остаются случайными N(0, 1), не обучаются


@dataclass
class DreamRecConfig(TrainConfig):
    model: DreamRecModelConfig


def build_dreamrec(cfg: DreamRecConfig) -> DreamRec:
    m = cfg.model
    return DreamRec(
        n_items=cfg.data.n_items,
        padding_idx=cfg.data.padding_idx,
        d_emb=m.d_emb,
        n_heads=m.n_heads,
        n_layers=m.n_layers,
        d_ff=m.d_ff,
        dropout=m.dropout,
        max_seq_len=cfg.data.max_seq_len,
        T=m.T,
        beta_schedule=m.beta_schedule,
        p_uncond=m.p_uncond,
        w_cfg=m.w_cfg,
        retrieval_metric=m.retrieval_metric,
        train_prefixes=m.train_prefixes,
        freeze_items=m.freeze_items,
        **_loss_kwargs(m),
    )


# --------------------------------------------------------------------------- #
# Предобработка замороженной таблицы товаров — секция preprocess (whitening.preprocess_items)
# --------------------------------------------------------------------------- #

@dataclass
class ItemPreprocessConfig:
    center:    bool          # true — вычесть среднее по товарам
    pca:       int | None    # k — проекция на топ-k главных компонент; null — без проекции
    scale_std: str           # global — один std на все координаты; per_component — свой у каждой; none — без масштаба
    l2_normalize: bool = False   # true — в конце нормировать строки (S_d опытов с истинами: center + l2_normalize)
    l2_radius: float | None = None   # после l2_normalize растянуть строки до этой длины (диффузия: √d)


def _preprocess_kwargs(p: ItemPreprocessConfig) -> dict:
    return dict(center=p.center, pca=p.pca, scale_std=p.scale_std,
                **({'l2_normalize': True} if p.l2_normalize else {}),
                **({'l2_radius': p.l2_radius} if p.l2_radius is not None else {}))


# --------------------------------------------------------------------------- #
# DreamRecText — DreamRec на замороженных текстовых эмбеддингах (TEM)
# --------------------------------------------------------------------------- #

@dataclass
class DreamRecTextModelConfig:
    preprocess:              ItemPreprocessConfig   # центрирование, PCA и масштаб TEM; кэш PCA — data.whitening_cache
    n_heads:                 int
    d_ff:                    int
    dropout:                 float
    T:                       int
    beta_schedule:           str      # exp, linear, cosine
    p_uncond:                float
    w_cfg:                   float
    retrieval_metric:        str      # cosine, dot, l2
    train_prefixes:          bool = False   # true — лосс на каждом префиксе истории за один проход
    loss:                    str = 'mse'    # mse — регрессия процесса; infonce — x̂_0 против таргета и негативов
    loss_metric:             str = 'dot'    # сходство в infonce: dot, cosine
    neg_ratio:               int = 64       # негативов на позитив (infonce)
    temperature:             float = 1.0    # логиты infonce = сходство / temperature
    n_layers:                int = 1        # число SASRec-блоков в энкодере истории


@dataclass
class DreamRecTextConfig(TrainConfig):
    data:  TextDataConfig
    model: DreamRecTextModelConfig


def build_dreamrec_text(cfg: DreamRecTextConfig) -> DreamRecText:
    m = cfg.model
    emb_raw = _text_embeddings(cfg.data)
    return _tag_shuffle(DreamRecText(
        item_embeddings_raw=emb_raw,
        padding_idx=cfg.data.padding_idx,
        **_preprocess_kwargs(m.preprocess),
        whitening_cache=cfg.data.whitening_cache,
        n_heads=m.n_heads,
        n_layers=m.n_layers,
        d_ff=m.d_ff,
        dropout=m.dropout,
        max_seq_len=cfg.data.max_seq_len,
        T=m.T,
        beta_schedule=m.beta_schedule,
        p_uncond=m.p_uncond,
        w_cfg=m.w_cfg,
        retrieval_metric=m.retrieval_metric,
        train_prefixes=m.train_prefixes,
        **_loss_kwargs(m),
    ), cfg.data)


# --------------------------------------------------------------------------- #
# DreamRecFMText — архитектура DreamRecText, генеративный процесс Flow Matching
# --------------------------------------------------------------------------- #

@dataclass
class DreamRecFMTextModelConfig:
    preprocess:              ItemPreprocessConfig   # центрирование, PCA и масштаб TEM; кэш PCA — data.whitening_cache
    n_heads:                 int
    d_ff:                    int
    dropout:                 float
    prediction:              str      # velocity — сеть предсказывает z_1 − z_0; x1 — сам z_1
    p_uncond:                float
    w_cfg:                   float
    retrieval_metric:        str      # cosine, dot, l2
    train_prefixes:          bool = False   # true — лосс на каждом префиксе истории за один проход
    loss:                    str = 'mse'    # mse — регрессия процесса; infonce — x̂_0 против таргета и негативов
    loss_metric:             str = 'dot'    # сходство в infonce: dot, cosine
    neg_ratio:               int = 64       # негативов на позитив (infonce)
    temperature:             float = 1.0    # логиты infonce = сходство / temperature
    n_layers:                int = 1        # число SASRec-блоков в энкодере истории


@dataclass
class DreamRecFMTextConfig(TrainConfig):
    data:  TextDataConfig
    model: DreamRecFMTextModelConfig


def build_dreamrec_fm_text(cfg: DreamRecFMTextConfig) -> DreamRecFMText:
    m = cfg.model
    emb_raw = _text_embeddings(cfg.data)
    return _tag_shuffle(DreamRecFMText(
        item_embeddings_raw=emb_raw,
        padding_idx=cfg.data.padding_idx,
        **_preprocess_kwargs(m.preprocess),
        whitening_cache=cfg.data.whitening_cache,
        n_heads=m.n_heads,
        n_layers=m.n_layers,
        d_ff=m.d_ff,
        dropout=m.dropout,
        max_seq_len=cfg.data.max_seq_len,
        prediction=m.prediction,
        p_uncond=m.p_uncond,
        w_cfg=m.w_cfg,
        retrieval_metric=m.retrieval_metric,
        train_prefixes=m.train_prefixes,
        **_loss_kwargs(m),
    ), cfg.data)


# --------------------------------------------------------------------------- #
# DreamRecAlphaFuse — DreamRec на эмбеддингах AlphaFuse, процесс DDPM
# --------------------------------------------------------------------------- #

@dataclass
class DreamRecAlphaFuseModelConfig:
    d_emb:            int              # = n_components PCA семантики
    null_dim:         int | None       # ровно одно из null_dim / null_thres
    null_thres:       float | None     # порог на собственные значения ковариации сырых TEM
    fusion:           str              # add — ID прибавляется к null-координатам; replace — заменяет их
    id_init:          str              # normal, zeros
    n_heads:          int
    d_ff:             int
    dropout:          float
    T:                int
    beta_schedule:    str              # exp, linear, cosine
    p_uncond:         float
    w_cfg:            float
    retrieval_metric: str              # cosine, dot, l2
    train_prefixes:   bool = False     # true — лосс на каждом префиксе истории за один проход
    loss:             str = 'mse'      # mse — регрессия процесса; infonce — x̂_0 против таргета и негативов
    loss_metric:      str = 'dot'      # сходство в infonce: dot, cosine
    neg_ratio:        int = 64         # негативов на позитив (infonce)
    temperature:      float = 1.0      # логиты infonce = сходство / temperature
    n_layers:         int = 1          # число SASRec-блоков в энкодере истории


@dataclass
class DreamRecAlphaFuseConfig(TrainConfig):
    data:  TextDataConfig
    model: DreamRecAlphaFuseModelConfig


def build_dreamrec_alphafuse(cfg: DreamRecAlphaFuseConfig) -> DreamRecAlphaFuse:
    m = cfg.model
    emb_raw = _text_embeddings(cfg.data)
    return _tag_shuffle(DreamRecAlphaFuse(
        item_embeddings_raw=emb_raw,
        padding_idx=cfg.data.padding_idx,
        d_emb=m.d_emb,
        null_dim=m.null_dim,
        null_thres=m.null_thres,
        fusion=m.fusion,
        id_init=m.id_init,
        whitening_cache=cfg.data.whitening_cache,
        n_heads=m.n_heads,
        n_layers=m.n_layers,
        d_ff=m.d_ff,
        dropout=m.dropout,
        max_seq_len=cfg.data.max_seq_len,
        T=m.T,
        beta_schedule=m.beta_schedule,
        p_uncond=m.p_uncond,
        w_cfg=m.w_cfg,
        retrieval_metric=m.retrieval_metric,
        train_prefixes=m.train_prefixes,
        **_loss_kwargs(m),
    ), cfg.data)


# --------------------------------------------------------------------------- #
# DreamRecCosmos — DreamRec с денойзером по мотивам COSMOS, источник эмбеддингов задаётся в конфиге
# --------------------------------------------------------------------------- #

@dataclass
class CosmosItemsConfig:
    source:            str               # learned — обучаемые с нуля; text — замороженные из emb_path;
                                         # sasrec — замороженная таблица из чекпойнта SASRec
    d_emb:             int | None = None   # только learned
    emb_path:          str | None = None   # только text
    sasrec_checkpoint: str | None = None   # только sasrec
    preprocess:        ItemPreprocessConfig | None = None   # только text и sasrec
    whitening_cache:   str | None = None   # только при preprocess.pca; кэш не проверяет эмбеддинги — свой на каждый источник


@dataclass
class CosmosModelConfig:
    items:            CosmosItemsConfig
    # энкодер истории
    n_heads:          int
    n_layers:         int
    d_ff:             int
    dropout:          float
    # денойзер
    n_blocks:         int              # ≥ 2
    denoiser_heads:   int
    mlp_mult:         int              # скрытый слой SwiGLU = d · mlp_mult
    denoiser_dropout: float            # dropout весов внимания
    # процесс DDPM и ретривал
    T:                int
    beta_schedule:    str              # exp, linear, cosine
    retrieval_metric: str              # cosine, dot, l2
    train_prefixes:   bool = False     # true — лосс на каждом префиксе истории за один проход
    target_window:    int = 1          # W: цель позиции — случайный из следующих W товаров; > 1 требует train_prefixes
    loss:             str = 'mse'      # mse — регрессия процесса; infonce — x̂_0 против таргета и негативов;
                                       # ce — x̂_0, full softmax по таблице товаров (как у SASRec)
    loss_metric:      str = 'dot'      # сходство в infonce и ce: dot, cosine
    neg_ratio:        int = 64         # негативов на позитив (infonce)
    temperature:      float = 1.0      # логиты infonce и ce = сходство / temperature
    train_items_only: bool = False     # true — в softmax ce только товары из train (см. GenerativeRecommender.loss_items)


@dataclass
class CosmosConfig(TrainConfig):
    model: CosmosModelConfig


_COSMOS_ITEM_FIELDS = {
    'learned': {'d_emb'},
    'text':    {'emb_path', 'preprocess'},
    'sasrec':  {'sasrec_checkpoint', 'preprocess'},
}


def _cosmos_items(cfg: CosmosConfig) -> ItemEmbedding:
    """
    Эмбеддинги товаров по model.items: в yaml заданы все поля своего источника и только они;
    whitening_cache — только при preprocess.pca (кэш базиса PCA).
    """
    i, d = cfg.model.items, cfg.data
    if i.source not in _COSMOS_ITEM_FIELDS:
        raise ValueError(f'model.items.source должен быть одним из {list(_COSMOS_ITEM_FIELDS)}, получено {i.source!r}')
    needed   = set(_COSMOS_ITEM_FIELDS[i.source])
    if i.preprocess is not None and i.preprocess.pca is not None:
        needed.add('whitening_cache')
    optional = set().union(*_COSMOS_ITEM_FIELDS.values(), {'whitening_cache'})
    given    = {name for name in optional if getattr(i, name) is not None}
    if given != needed:
        raise ValueError(f'model.items при source={i.source}: нет полей {sorted(needed - given)}, '
                         f'лишние поля {sorted(given - needed)}')

    if i.source == 'learned':
        return ItemEmbedding.learned(d.n_items, i.d_emb, d.padding_idx)

    emb = (load_item_embeddings(i.emb_path) if i.source == 'text'
           else load_sasrec_item_embeddings(i.sasrec_checkpoint, d.n_items))
    print(f'Item embeddings ({i.source}): {emb.shape}')
    if emb.shape[0] != d.n_items:
        raise ValueError(f'В эмбеддингах {emb.shape[0]} строк, а в конфиге n_items={d.n_items}')
    items = ItemEmbedding.text(emb, d.padding_idx, **_preprocess_kwargs(i.preprocess),
                               whitening_cache=i.whitening_cache)
    items.info['item_embedding'] = i.source
    return items


def build_cosmos(cfg: CosmosConfig) -> DreamRecCosmos:
    m = cfg.model
    return DreamRecCosmos(
        items=_cosmos_items(cfg),
        n_heads=m.n_heads,
        n_layers=m.n_layers,
        d_ff=m.d_ff,
        dropout=m.dropout,
        max_seq_len=cfg.data.max_seq_len,
        n_blocks=m.n_blocks,
        denoiser_heads=m.denoiser_heads,
        mlp_mult=m.mlp_mult,
        denoiser_dropout=m.denoiser_dropout,
        T=m.T,
        beta_schedule=m.beta_schedule,
        retrieval_metric=m.retrieval_metric,
        train_prefixes=m.train_prefixes,
        target_window=m.target_window,
        loss_items=_loss_items(cfg),
        **_loss_kwargs(m),
    )


# --------------------------------------------------------------------------- #
# SASRecText — SASRec на замороженной таблице товаров, той же, что у DreamRecCosmos
# --------------------------------------------------------------------------- #

@dataclass
class SASRecTextModelConfig:
    items:       CosmosItemsConfig  # как у dreamrec_cosmos, кроме source: learned — для него есть обычный sasrec
    n_heads:     int
    n_layers:    int
    d_ff:        int
    dropout:     float
    loss:        str
    neg_ratio:   int
    temperature: float
    retrieval_metric: str         # cosine, dot
    train_prefixes: bool = False  # true — лосс на каждой позиции за один forward
    loss_metric: str = 'cosine'   # сходство в лоссе: cosine, dot
    target_window: int = 1        # W: сколько следующих товаров правильны; > 1 требует train_prefixes и loss: ce
    train_items_only: bool = False   # true — в softmax лосса только товары из train (см. SASRec.loss_items)


@dataclass
class SASRecTextConfig(TrainConfig):
    model: SASRecTextModelConfig


def build_sasrec_text(cfg: SASRecTextConfig) -> SASRec:
    """d_model — размерность таблицы товаров (n_components), выход привязан к ней же (tie_weights)."""
    if cfg.model.items.source == 'learned':
        raise ValueError("sasrec_text: model.items.source=learned — это обычный sasrec (model_type: sasrec)")
    return _sasrec_on(cfg, _cosmos_items(cfg))


def _sasrec_on(cfg: SASRecTextConfig, items: nn.Module) -> SASRec:
    """SASRec с внешней таблицей товаров items: d_model = items.d_emb, выход привязан к ней (tie_weights)."""
    m = cfg.model
    return SASRec(
        n_items=cfg.data.n_items,
        padding_idx=cfg.data.padding_idx,
        d_model=items.d_emb,
        n_heads=m.n_heads,
        n_layers=m.n_layers,
        d_ff=m.d_ff,
        dropout=m.dropout,
        max_seq_len=cfg.data.max_seq_len,
        tie_weights=True,
        loss=m.loss,
        neg_ratio=m.neg_ratio,
        temperature=m.temperature,
        loss_metric=m.loss_metric,
        retrieval_metric=m.retrieval_metric,
        train_prefixes=m.train_prefixes,
        items=items,
        target_window=m.target_window,
        loss_items=_loss_items(cfg),
    )


# --------------------------------------------------------------------------- #
# SASRecDelta — SASRec на замороженной таблице + обучаемая поправка ограниченной нормы
# (Let It Go? Not Quite, github.com/ArtemF42/let-it-go)
# --------------------------------------------------------------------------- #

@dataclass(kw_only=True)
class SASRecDeltaModelConfig(SASRecTextModelConfig):
    max_delta_ratio: float | None   # ‖d_i‖ ≤ max_delta_ratio · ‖c_i‖, у авторов 0.5 при ‖c_i‖ = 1;
                                    # null — без границы, d = 0 на старте: content init + дообучение всей таблицы


@dataclass
class SASRecDeltaConfig(TrainConfig):
    model: SASRecDeltaModelConfig


def build_sasrec_delta(cfg: SASRecDeltaConfig) -> SASRec:
    """
    Эмбеддинг товара — c_i + d_i (models.components.DeltaItemEmbedding), энкодер и лосс — как у sasrec_text,
    так что от него модель отличается только поправкой d. У товаров, которых нет в train, d_i = 0: как у
    авторов, их эмбеддинг — чистый контент. При max_delta_ratio: null граница снята — это вариант авторов
    content init: таблица стартует с контента и обучается целиком, новые товары на инференсе — контент.
    """
    if cfg.model.items.source == 'learned':
        raise ValueError('sasrec_delta: model.items.source=learned — поправка к обучаемой таблице не имеет смысла; '
                         'нужен text или sasrec')
    new_items = new_item_mask(cfg.data.data_dir, cfg.data.n_items)
    items = DeltaItemEmbedding(_cosmos_items(cfg), cfg.model.max_delta_ratio, frozen_items=new_items)
    ratio = cfg.model.max_delta_ratio
    print(f'Поправка d: обучается у {items.info["delta_trainable_items"]:,} товаров из {cfg.data.n_items:,}, '
          + (f'‖d_i‖ ≤ {ratio}·‖c_i‖' if ratio is not None else 'без границы (content init, d = 0 на старте)'))
    return _sasrec_on(cfg, items)


# --------------------------------------------------------------------------- #
# Реестр
# --------------------------------------------------------------------------- #
# SASRecDistill — текстовый SASRec на мягких целях учителя (кросс-фиттинг), см. models.distill
# --------------------------------------------------------------------------- #

@dataclass(kw_only=True)
class SASRecDistillModelConfig(SASRecTextModelConfig):
    variant:         str                    # A — реальный ответ; C — CE по p_T; D — CE по top_m p_T; E — гладкий Recall@K
    teachers:        tuple[str, ...] = ()   # конфиги учителей частей по порядку частей (scripts/teacher_folds.py)
    teacher_ckpt:    str = 'best.pt'
    teacher_calib:   str | None = None      # шаблон json калибровки с {fold}: τ части — report['B']['tau']
    user_folds:      str | None = None      # parquet user_id → fold
    top_m:           int = 50               # D
    k_recall:        int = 50               # E
    e_tau0:          float = 1.0            # E: τ гладкого порога в стандартных отклонениях косинусов, в начале
    e_tau1:          float = 0.1            # E: в конце
    e_steps:         int = 10_000           # E: шагов до e_tau1
    e_lambda:        float = 10.0           # E: лосс = лосс D + e_lambda · гладкий Recall
    init_checkpoint: str | None = None      # старт с весов другой модели (E — с модели C)


@dataclass
class SASRecDistillConfig(TrainConfig):
    model: SASRecDistillModelConfig


def build_sasrec_distill(cfg: SASRecDistillConfig) -> nn.Module:
    import json

    import pandas as pd
    import torch

    from models.distill import SASRecDistill

    m = cfg.model
    teachers, fold_of_row = [], None
    if m.variant != 'A':
        for f, path in enumerate(m.teachers):
            spec, tcfg = load_model_config(Path(path))
            t = spec.build(tcfg)
            ck = {}
            if m.teacher_ckpt != 'random':                                   # random — только проверка кода
                ck = torch.load(Path(tcfg.output.dir) / tcfg.output.run_name / m.teacher_ckpt, map_location='cpu')
                t.load_state_dict(ck['model_state'])
            tau = json.loads(Path(m.teacher_calib.format(fold=f)).read_text(encoding='utf-8'))['B']['tau']
            teachers.append((t, float(tau)))
            print(f'Учитель части {f}: {tcfg.output.run_name}, эпоха {ck.get("epoch", "?")}, τ = {tau:.3f}')
        folds = pd.read_parquet(m.user_folds).set_index('user_id')['fold']
        uid = pd.read_pickle(Path(cfg.data.data_dir) / 'train_data.df')['user_id'].astype(str)
        fold_of_row = torch.as_tensor(uid.map(folds).to_numpy().copy(), dtype=torch.long)
        if (fold_of_row < 0).any():
            raise ValueError('у части строк обучающих данных нет части кросс-фиттинга')
    items = _cosmos_items(cfg)
    model = SASRecDistill(
        variant=m.variant, teachers=teachers, fold_of_row=fold_of_row, top_m=m.top_m, k_recall=m.k_recall,
        e_tau0=m.e_tau0, e_tau1=m.e_tau1, e_steps=m.e_steps, e_lambda=m.e_lambda,
        n_items=cfg.data.n_items, padding_idx=cfg.data.padding_idx, d_model=items.d_emb, n_heads=m.n_heads,
        n_layers=m.n_layers, d_ff=m.d_ff, dropout=m.dropout, max_seq_len=cfg.data.max_seq_len, tie_weights=True,
        loss=m.loss, neg_ratio=m.neg_ratio, temperature=m.temperature, loss_metric=m.loss_metric,
        retrieval_metric=m.retrieval_metric, train_prefixes=m.train_prefixes, items=items,
        loss_items=_loss_items(cfg),
    )
    if m.init_checkpoint:
        ck = torch.load(m.init_checkpoint, map_location='cpu')
        missing, unexpected = model.load_state_dict(ck['model_state'], strict=False)
        print(f'Старт с {m.init_checkpoint} (эпоха {ck.get("epoch", "?")}); не найдено {missing}, лишние {unexpected}')
        model.step.zero_()
    return model


# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ModelSpec:
    """Класс конфига этого типа модели и сборка модели по нему."""
    config_cls: type[TrainConfig]
    build:      Callable[[TrainConfig], nn.Module]


# --------------------------------------------------------------------------- #
# DiffuRec — перенос из D:/Skoltech/Thesis/DiffuRec на нашу таблицу товаров (models/diffurec.py)
# --------------------------------------------------------------------------- #

@dataclass
class DiffuRecModelConfig:
    items:              CosmosItemsConfig   # как у dreamrec_cosmos; source: learned — обучаемые ID, как в оригинале
    n_blocks:           int                 # блоков трансформера денойзера (оригинал: 4)
    n_heads:            int                 # оригинал: 4
    ff_mult:            int                 # скрытый слой FFN = d · ff_mult (оригинал: 4)
    dropout:            float               # оригинал: 0.1
    emb_dropout:        float               # dropout эмбеддингов истории (оригинал: 0.3)
    T:                  int                 # шагов диффузии (оригинал: 32)
    noise_schedule:     str                 # linear, cosine, sqrt, trunc_cos, trunc_lin (оригинал), pw_lin
    lambda_uncertainty: float               # λ₀: λ ~ N(λ₀, λ₀) — вес x_t на позициях истории (оригинал: 0.001)
    temperature:        float               # логиты CE = ⟨x̂_0, e⟩ / temperature
    retrieval_metric:   str = 'dot'
    rescale_timesteps:  bool = True         # t · 1000 / T в эмбеддинг времени (оригинал: true)
    train_prefixes:     bool = True         # каждый префикс — пример (оригинал), prefix_samples штук на строку
    prefix_samples:     int = 4
    sampling_mode:      str = 'original'    # original | one_step_zero | no_noise
    train_items_only:   bool = False        # true — в softmax CE только товары из train


@dataclass
class DiffuRecConfig(TrainConfig):
    model: DiffuRecModelConfig


def build_diffurec(cfg: DiffuRecConfig) -> DiffuRec:
    m = cfg.model
    return DiffuRec(
        items=_cosmos_items(cfg),
        n_blocks=m.n_blocks,
        n_heads=m.n_heads,
        ff_mult=m.ff_mult,
        dropout=m.dropout,
        emb_dropout=m.emb_dropout,
        T=m.T,
        noise_schedule=m.noise_schedule,
        lambda_uncertainty=m.lambda_uncertainty,
        rescale_timesteps=m.rescale_timesteps,
        temperature=m.temperature,
        train_prefixes=m.train_prefixes,
        prefix_samples=m.prefix_samples,
        retrieval_metric=m.retrieval_metric,
        sampling_mode=m.sampling_mode,
        loss_items=_loss_items(cfg),
    )


MODELS: dict[str, ModelSpec] = {
    'diffurec':           ModelSpec(DiffuRecConfig,          build_diffurec),
    'sasrec':             ModelSpec(SASRecConfig,            build_sasrec),
    'sasrec_alphafuse':   ModelSpec(SASRecAlphaFuseConfig,   build_sasrec_alphafuse),
    'sasrec_text':        ModelSpec(SASRecTextConfig,        build_sasrec_text),
    'sasrec_delta':       ModelSpec(SASRecDeltaConfig,       build_sasrec_delta),
    'sasrec_distill':     ModelSpec(SASRecDistillConfig,     build_sasrec_distill),
    'dreamrec':           ModelSpec(DreamRecConfig,          build_dreamrec),
    'dreamrec_text':      ModelSpec(DreamRecTextConfig,      build_dreamrec_text),
    'dreamrec_fm_text':   ModelSpec(DreamRecFMTextConfig,    build_dreamrec_fm_text),
    'dreamrec_alphafuse': ModelSpec(DreamRecAlphaFuseConfig, build_dreamrec_alphafuse),
    'dreamrec_cosmos':    ModelSpec(CosmosConfig,            build_cosmos),
}


def load_model_config(config_path: str | Path) -> tuple[ModelSpec, TrainConfig]:
    """Читает model_type из yaml и загружает конфиг классом соответствующей модели."""
    with open(config_path, encoding='utf-8') as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict) or 'model_type' not in raw:
        raise ValueError(f'{config_path}: нет ключа model_type; допустимые: {list(MODELS)}')

    model_type = raw['model_type']
    if model_type not in MODELS:
        raise ValueError(f'{config_path}: неизвестный model_type {model_type!r}; '
                         f'допустимые: {list(MODELS)}')

    spec = MODELS[model_type]
    return spec, load_config(config_path, spec.config_cls)
