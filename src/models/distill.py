"""
Текстовый SASRec, обучаемый на мягких целях учителя (SASRec с ID): дистилляция и «нацеленность» на область высокой
плотности распределения следующего товара.

Ученик — SASRec на замороженной таблице товаров (в опыте — S_1024: Qwen, центрирование, нормировка строк); скор
s_i = scale · ⟨h, e_i⟩, h без нормировки (норма под пользователя), scale = exp(log_scale) — обучаемый общий множитель.
Выдача — по ⟨h, e_i⟩ по всему каталогу (scale на порядок не влияет); softmax лосса — по тёплым товарам (loss_items).

Цели (variant), для каждой позиции истории (train_prefixes):
  A — CE по реальному следующему товару (базовый уровень);
  C — CE с мягкой целью p_T: −Σ p_T(i) log softmax(s)_i (стремится к v_CE);
  D — то же, но p_T обрезано до top_m самых вероятных и перенормировано (нацеленность, дешёвая цель);
  E — гладкая замена Recall@K с весами p_T: −Σ p_T(i) σ((ĉ_i − θ) / (τ_E · std ĉ)), ĉ_i = ⟨h/‖h‖, e_i⟩, θ — K-й по
      величине ĉ по всему каталогу, std — разброс ĉ по каталогу (отступ в единицах разброса: нечувствителен к
      «сплющиванию» косинусов); τ_E (в стандартных отклонениях) убывает от e_tau0 до e_tau1 за e_steps шагов.
      С якорем: лосс E = (лосс D) + e_lambda · (гладкий Recall) — без якоря сеть теряет ранжирование.
p_T — кросс-фиттинг (scripts/teacher_folds.py): строка обучающих данных → часть пользователя f → учитель части f
(его последовательностей не видел), softmax(логиты / τ_f) по товарам, которые учитель f видел. Учителя заморожены и
не входят в state_dict. Без номеров строк (val loss) — всегда цель A.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.sasrec import SASRec

VARIANTS = ('A', 'C', 'D', 'E')


class SASRecDistill(SASRec):
    wants_rows = True

    def __init__(self, *, variant: str, teachers: list | None = None, fold_of_row: torch.LongTensor | None = None,
                 top_m: int = 50, k_recall: int = 50, e_tau0: float = 1.0, e_tau1: float = 0.1,
                 e_steps: int = 10_000, e_lambda: float = 10.0, **sasrec_kwargs):
        """teachers — список (модель SASRec с ID, τ) по частям; fold_of_row — (n_train_rows,) номер части строки."""
        super().__init__(**sasrec_kwargs)
        if variant not in VARIANTS:
            raise ValueError(f'variant должен быть одним из {VARIANTS}, получено {variant!r}')
        if variant != 'A' and (not teachers or fold_of_row is None):
            raise ValueError(f'вариант {variant} требует учителей и fold_of_row')
        if self.loss != 'ce' or not self.train_prefixes or self.items is None or self.loss_metric != 'dot':
            raise ValueError('SASRecDistill: нужны loss=ce, loss_metric=dot, train_prefixes=true и внешняя таблица товаров')
        self.variant, self.top_m, self.k_recall = variant, top_m, k_recall
        self.e_tau0, self.e_tau1, self.e_steps, self.e_lambda = e_tau0, e_tau1, e_steps, e_lambda
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / self.temperature)))
        self.register_buffer('step', torch.zeros((), dtype=torch.long))
        self.register_buffer('fold_of_row', fold_of_row if fold_of_row is not None else torch.zeros(0, dtype=torch.long),
                             persistent=False)
        self.__dict__['_teachers'] = list(teachers or [])                # не модули: вне state_dict и оптимизатора
        for t, _ in self._teachers:
            t.eval().requires_grad_(False)

    # ------------------------------------------------------------------ #

    def _scores(self, h: torch.Tensor) -> torch.Tensor:
        """(N, d) → (N, n_items) float: scale · ⟨h, e⟩."""
        return self.log_scale.exp().float() * (h.float() @ self._item_table().float().T)

    @torch.no_grad()
    def teacher_p(self, history: torch.LongTensor, mask: torch.FloatTensor, rows: torch.LongTensor) -> torch.Tensor:
        """Мягкие цели (N_valid, n_items) в порядке позиций valid = mask > 0 (по строкам, слева направо)."""
        valid = mask > 0
        folds = self.fold_of_row[rows]
        P = torch.zeros(int(valid.sum()), self.n_items, device=history.device)
        owner = valid.nonzero()[:, 0]                                       # строка батча каждой позиции
        for f in folds.unique().tolist():
            t, tau = self._teachers[f]
            if next(t.parameters()).device != history.device:
                t.to(history.device)
            sub = folds == f
            hf = t.encode(history[sub], mask[sub])[valid[sub]].float()
            z = (hf @ t._item_table().float().T) / tau
            if t.loss_items is not None:
                z = z.masked_fill(~t.loss_items, float('-inf'))             # товары, которых учитель f не видел
            P[sub[owner]] = z.softmax(-1)
        return P

    def compute_loss(self, history: torch.LongTensor, target: torch.LongTensor, mask: torch.FloatTensor,
                     rows: torch.LongTensor | None = None) -> torch.Tensor:
        if not self.train_prefixes:                                          # val loss: вся история → цель, цель A
            return F.cross_entropy(self._mask_loss_items(self._scores(self.forward(history, mask))), target)
        valid = mask > 0
        h = self.encode(history, mask)[valid]                                # (N, d)
        if self.variant == 'A' or rows is None:
            labels = torch.cat([history[:, 1:], target[:, None]], dim=1)[valid]
            return F.cross_entropy(self._mask_loss_items(self._scores(h)), labels)
        P = self.teacher_p(history, mask, rows)
        if self.training:
            self.step += 1
        def ce(target_p: torch.Tensor) -> torch.Tensor:
            logp = self._mask_loss_items(self._scores(h)).log_softmax(-1)
            return -(target_p * logp.masked_fill(target_p == 0, 0.0)).sum(-1).mean()

        def top(target_p: torch.Tensor) -> torch.Tensor:
            v, i = target_p.topk(self.top_m, dim=-1)
            t = torch.zeros_like(target_p).scatter_(1, i, v)
            return t / t.sum(1, keepdim=True)

        if self.variant == 'C':
            return ce(P)
        if self.variant == 'D':
            return ce(top(P))
        # E: гладкий Recall@K по косинусу, порог — K-й скор по всему каталогу; отступ — в единицах разброса
        # косинусов пользователя (цель не меняется от сдвига и масштаба косинусов)
        c = F.normalize(h.float(), dim=-1) @ self._item_table().float().T
        theta = c.topk(self.k_recall, dim=-1).values[:, -1:]
        z = (c - theta) / (c.std(dim=-1, keepdim=True) + 1e-6)              # не меняется от сдвига и масштаба c
        frac = min(1.0, self.step.item() / max(self.e_steps, 1))
        tau = self.e_tau0 * (self.e_tau1 / self.e_tau0) ** frac
        recall = -(P * torch.sigmoid(z / tau)).sum(-1).mean()
        # якорь — цель D: без него сеть при обучении одной гладкой целью теряет ранжирование (на свободном векторе
        # та же цель выдачу не портит — дело в динамике обучения общих весов, а не в оптимуме цели)
        return ce(top(P)) + self.e_lambda * recall

    def config(self) -> dict:
        return {**super().config(), 'distill_variant': self.variant, 'top_m': self.top_m, 'k_recall': self.k_recall,
                'e_tau0': self.e_tau0, 'e_tau1': self.e_tau1, 'e_steps': self.e_steps, 'e_lambda': self.e_lambda,
                'teachers': len(self._teachers)}
