"""
Ранжирование каталога по частотам сэмплов генеративной модели — оценка распределения выученного сэмплера
после округления до товара:

    π_diff,i(h) = P(round(x_0) = i | h),   π̂_i = (1/M) Σ_m 1[round(x_0^(m)) = i],

round — ближайший товар по model.retrieval_metric (на синтетике товары на сфере, там это скалярное произведение).

Выдача — товары по убыванию счётчика. Товары с равными счётчиками, в том числе все непросэмплированные (ноль),
образуют группу равных: их порядок случайный, и метрика усредняется по нему. Если ответ лежит в группе на
позициях a … b, его вклад — среднее вклада по позициям r = a … b. Recall и NDCG — суммы по ответам, поэтому
их матожидание по случайному порядку внутри групп считается точно, без перебора. HR нелинеен и здесь не считается.

Кривая по M — по вложенным префиксам одного прогона: счётчики при M = 10 — первые 10 сэмплов из тех же 10⁴.

    counts = sample_counts(model, history, mask, grid=(10, 100, 1000, 10_000), num_steps=50, samples_per_call=500)
    scores = exclude_seen(counts[1000].float(), history)
    per_user = tie_averaged_metrics(scores, targets, ks=(20, 50))     # {'NDCG@20': (B,), 'Recall@50': (B,), ...}
"""

from __future__ import annotations

from typing import Sequence

import torch

from models.dreamrec import retrieve


# --------------------------------------------------------------------------- #
# Счётчики
# --------------------------------------------------------------------------- #

def round_samples(samples: torch.Tensor, items: torch.Tensor, metric: str,
                  max_scores: int = 2 ** 26) -> torch.LongTensor:
    """
    Ближайший товар к каждому сэмплу: (n, B, d) → (n, B). Сэмплы идут кусками, чтобы матрица сходств
    кусок × каталог не превышала max_scores элементов.
    """
    flat = samples.reshape(-1, samples.shape[-1])
    chunk = max(1, max_scores // items.shape[0])
    nearest = [retrieve(flat[i:i + chunk], items, metric, 1)[:, 0] for i in range(0, flat.shape[0], chunk)]
    return torch.cat(nearest).view(samples.shape[:-1])


@torch.no_grad()
def sample_counts_by_metric(model, history: torch.LongTensor, mask: torch.FloatTensor, grid: Sequence[int],
                            num_steps: int | None, samples_per_call: int, metrics: Sequence[str],
                            w_cfg: float | None = None,
                            subsets: dict[str, torch.LongTensor] | None = None) -> dict[str, dict[int, torch.Tensor]]:
    """
    Счётчики округлённых сэмплов (B, n_items), int32: {метрика округления: {M: счётчики}}. Все метрики
    округляют одни и те же сэмплы; M из grid — вложенные префиксы одного прогона.

    Метрика вида 'l2@warm' — округление только среди товаров subsets['warm'] (номера каталога); счётчики — всё
    равно (B, n_items), вне подмножества нули.

    Сэмплы идут порциями по samples_per_call на пользователя (model.sample_many): за вызов через денойзер
    проходит B · samples_per_call строк — по нему подбирается память. Границы порций совпадают с точками grid.
    """
    grid = sorted(set(grid))
    if not grid or grid[0] < 1:
        raise ValueError(f'grid — положительные M, получено {grid}')
    if samples_per_call < 1:
        raise ValueError(f'samples_per_call должен быть ≥ 1, получено {samples_per_call}')
    if not metrics:
        raise ValueError('metrics — хотя бы одна метрика округления')
    items = model.items.table
    counts = {m: torch.zeros(history.shape[0], items.shape[0], dtype=torch.int32, device=history.device)
              for m in metrics}
    out: dict[str, dict[int, torch.Tensor]] = {m: {} for m in metrics}
    done = 0
    for stop in grid:
        while done < stop:
            n = min(samples_per_call, stop - done)
            samples = model.sample_many(history, mask, n, num_steps, w_cfg)
            for m in metrics:
                metric, _, sub = m.partition('@')
                if sub:                                                             # только среди подмножества
                    ids = subsets[sub]
                    nearest = ids[round_samples(samples, items[ids], metric)]
                else:
                    nearest = round_samples(samples, items, metric)                 # (n, B)
                counts[m].scatter_add_(1, nearest.T, torch.ones_like(nearest.T, dtype=torch.int32))
            done += n
        for m in metrics:
            out[m][stop] = counts[m].clone()
    return out


def sample_counts(model, history: torch.LongTensor, mask: torch.FloatTensor, grid: Sequence[int],
                  num_steps: int | None, samples_per_call: int,
                  w_cfg: float | None = None) -> dict[int, torch.Tensor]:
    """sample_counts_by_metric с одной метрикой округления — model.retrieval_metric: {M: счётчики (B, n_items)}."""
    metric = model.retrieval_metric
    return sample_counts_by_metric(model, history, mask, grid, num_steps, samples_per_call, (metric,), w_cfg)[metric]


def exclude_seen(scores: torch.Tensor, history: torch.LongTensor) -> torch.Tensor:
    """
    Товары истории — вне выдачи: их оценка −∞, они ниже всех, в том числе ниже группы нулей, и на позиции
    остальных товаров не влияют. Индексы ≥ n_items в history — padding.
    """
    n_items = scores.shape[1]
    seen = torch.zeros(scores.shape[0], n_items + 1, dtype=torch.bool, device=scores.device)
    seen.scatter_(1, history.clamp(max=n_items), True)
    return scores.masked_fill(seen[:, :n_items], float('-inf'))


# --------------------------------------------------------------------------- #
# Метрики с усреднением по группам равных
# --------------------------------------------------------------------------- #

def tie_bounds(scores: torch.Tensor, targets: torch.LongTensor) -> tuple[torch.LongTensor, torch.LongTensor]:
    """
    Позиции a и b (с 1) группы равных каждого ответа: a = 1 + #{s > s_t}, b = #{s ≥ s_t}. (B, T) каждая;
    у свободных мест (target = −1) значения бессмысленны — их отбрасывает маска.
    """
    t_scores = scores.gather(1, targets.clamp(min=0))                     # (B, T)
    above = torch.stack([(scores > t_scores[:, j:j + 1]).sum(1) for j in range(targets.shape[1])], dim=1)
    ties  = torch.stack([(scores == t_scores[:, j:j + 1]).sum(1) for j in range(targets.shape[1])], dim=1)
    return above + 1, above + ties


def tie_averaged_metrics(scores: torch.Tensor, targets: torch.LongTensor,
                         ks: Sequence[int]) -> dict[str, torch.Tensor]:
    """
    Recall@K и NDCG@K по пользователям при случайном порядке внутри групп равных — их матожидание.

    Определения как в evaluate.set_metrics: Recall = |top-K ∩ F_u| / |F_u|, NDCG = DCG / IDCG, IDCG — min(|F_u|, K)
    ответов на первых местах. У ответа в группе на позициях a … b:
        P(позиция ≤ K)              = clip((K − a + 1) / (b − a + 1), 0, 1),
        E[1/log2(r + 1) · 1(r ≤ K)] = (G(min(b, K)) − G(min(a − 1, K))) / (b − a + 1),  G(r) = Σ_{j ≤ r} 1/log2(j + 1).

    Args:
        scores:  (B, n_items) — чем больше, тем выше в выдаче; −∞ — вне выдачи (exclude_seen).
        targets: (B, T) — ответы, свободные места −1. Ответ с оценкой −∞ (был в истории) не находится.

    Returns:
        {'Recall@K': (B,), 'NDCG@K': (B,)} float; у пользователей без ответов — NaN (в среднее не входят,
        как в set_metrics; среднее — nanmean).
    """
    real = targets >= 0
    n_rel = real.sum(1)
    a, b = tie_bounds(scores, targets)
    reachable = real & torch.isfinite(scores.gather(1, targets.clamp(min=0)))
    size = (b - a + 1).float()
    max_k = max(ks)
    disc = 1.0 / torch.log2(torch.arange(1, max_k + 1, device=scores.device, dtype=torch.float) + 1.0)
    G = torch.cat([disc.new_zeros(1), disc.cumsum(0)])                    # G[r] = Σ_{j ≤ r}, G[0] = 0
    nan = torch.full_like(n_rel, float('nan'), dtype=torch.float)

    out: dict[str, torch.Tensor] = {}
    for k in ks:
        p_in = ((k - a + 1).float() / size).clamp(0.0, 1.0) * reachable
        gain = (G[b.clamp(max=k)] - G[(a - 1).clamp(max=k)]) / size * reachable
        ideal = G[n_rel.clamp(max=k)]
        out[f'Recall@{k}'] = torch.where(n_rel > 0, p_in.sum(1) / n_rel.clamp(min=1), nan)
        out[f'NDCG@{k}']   = torch.where(n_rel > 0, gain.sum(1) / ideal.clamp(min=1e-12), nan)
    return out
