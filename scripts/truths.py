"""
Общая часть опытов с «истинным» распределением следующего товара p(· | h) на Books: сплит пользователей
(scripts/truth_split.py) и три истины для пользователей test.

  own     — «свои ответы»: смесь равномерных r-окрестностей ответов F пользователя (все ответы, полный каталог):
            p(i | h) = (1/|F|) Σ_{t ∈ F} (1/r) [i ∈ N_r(t)], N_r(t) — r ближайших к t книг полного пространства Qwen;
            интерес — окрестность ответа (вес 1/|F|, центр — нормированное среднее её книг в S_d); параметр r.
  knn     — «соседи»: k ближайших пользователей val по истории (мешок кластеров k-means --sim-k, TF-IDF, косинус; сам
            пользователь исключён, соседи — любые пользователи val), их ответы (все), сглаженные r ближайшими книгами,
            каждый сосед с весом 1/k (соседи без ответов пропускаются, p перенормируется); интересы — кластеры k-means
            --interest-k; параметры k, r. Полный каталог.
  teacher — учитель (ансамбль SASRec с ID, scripts/teacher_calibrate.py): p_T = softmax(логиты / τ) по тёплому
            каталогу, ответы не нужны; параметр M — оставить M самых вероятных (all — без обрезки, M95/M80/M50 —
            из калибровки на val-calib, или число); интересы — кластеры k-means. Тёплый каталог.

Пользователи — первые N test в фиксированном порядке (test_users): у всех опытов одни и те же.
Номера товаров в p — в каталоге Setup (truth_tables.Setup; при items=тёплые — позиции среди тёплых).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from truth_tables import ROOT
from val_ce_vs_sample import build_w
from val_ce_vs_sample_knn import build_p, history_vectors, interests

F = torch.nn.functional
SPLIT = ROOT / 'data/processed/books_truth'
TRUTHS = ('own', 'knn', 'teacher')


def test_users(n: int) -> np.ndarray:
    """Первые n пользователей test (строки val books_temporal) в фиксированном порядке; n = 0 — все."""
    rows = np.load(SPLIT / 'test_rows.npy')
    return rows if not n else rows[:n]


def warm_items() -> np.ndarray:
    """Номера тёплых товаров (были в train), по возрастанию."""
    return np.nonzero(np.load(SPLIT / 'warm_items.npy'))[0]


def catalog_items(truth: str) -> np.ndarray | None:
    """Каталог истины: учитель — тёплые товары, остальные — весь (None)."""
    return warm_items() if truth == 'teacher' else None


def truth_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument('--truth', choices=TRUTHS, required=True)
    ap.add_argument('--rs', type=int, nargs='+', help='own: по умолчанию 5 25 100 500; knn: 1 5 25')
    ap.add_argument('--ks', type=int, nargs='+', default=[50, 200], help='knn: число соседей')
    ap.add_argument('--sim-k', type=int, default=500, help='knn: кластеров k-means для сходства историй')
    ap.add_argument('--interest-k', type=int, default=200, help='knn, teacher: кластеров k-means — интересы')
    ap.add_argument('--teacher-p', type=Path, default=ROOT / 'checkpoints/books_truth/teacher_p.npz',
                    help='teacher: логиты учителя (scripts/teacher_calibrate.py)')
    ap.add_argument('--Ms', nargs='+', default=['all', 'M95', 'M80', 'M50'],
                    help='teacher: all — без обрезки, M95/M80/M50 — из калибровки, или число')


class Truth:
    """Истина args.truth для пользователей users (строки val) в каталоге Setup S."""

    def __init__(self, args, S, users: np.ndarray, items: np.ndarray | None):
        self.name, self.S, self.users, self.items = args.truth, S, users, items
        dev = S.dev
        self.nbr = self.pos = self.lab_int = None
        if items is not None and self.name != 'teacher':
            raise ValueError('урезанный каталог — только у учителя')
        lab = lambda k: np.load(ROOT / f'checkpoints/books_kmeans_c{k}.npy')[items if items is not None else slice(None)]
        if self.name == 'own':
            rs = args.rs or [5, 25, 100, 500]
            self.grid = [{'r': r} for r in rs]
            self.nbr, self.pos = S.neighbours(np.unique(np.concatenate([S.T[u] for u in users])), max(rs))
        elif self.name == 'knn':
            rs = args.rs or [1, 5, 25]
            self.grid = [{'k': k, 'r': r} for k in args.ks for r in rs]
            Hv = torch.as_tensor(history_vectors(S.seqs, lab(args.sim_k), args.sim_k), device=dev)
            ut = torch.as_tensor(users, device=dev)
            knn = []
            for s in range(0, len(users), 2048):                                   # соседи — любые пользователи val
                sim = Hv[ut[s:s + 2048]] @ Hv.T
                sim[torch.arange(len(sim), device=dev), ut[s:s + 2048]] = -2       # без самого себя
                knn.append(sim.topk(max(args.ks), 1).indices.cpu().numpy())
            self.knn = np.concatenate(knn)
            self.nbr, self.pos = S.neighbours(np.unique(np.concatenate([S.T[n] for n in np.unique(self.knn)])), max(rs))
        else:
            from teacher_calibrate import load_teacher_p
            z = np.load(args.teacher_p)
            row = {int(u): i for i, u in enumerate(z['users'])}
            missing = [int(u) for u in users if int(u) not in row]
            assert not missing, f'у учителя нет {len(missing)} пользователей (логиты посчитаны для меньшего числа test)'
            self.t_rows = torch.as_tensor([row[int(u)] for u in users], device=dev)
            cols = None if items is None else torch.as_tensor(items, device=dev)
            assert items is None or np.array_equal(z['warm_ids'], items), 'тёплый каталог учителя ≠ warm_items.npy'
            self.grid, self.p_T = [], {}
            for m in args.Ms:
                M = None if m == 'all' else int(z[m]) if m in z.files else int(m)
                label = 'весь' if M is None else f'{m} = {M}' if m in z.files else str(M)
                self.grid.append({'M': label})
                p = load_teacher_p(args.teacher_p, M, dev)[1][self.t_rows]
                self.p_T[label] = p if cols is None else p[:, cols]
            print(f'Учитель: τ = {float(z["tau"]):.3f}; M: {[g["M"] for g in self.grid]}', flush=True)
        if self.name != 'own':
            self.lab_int = torch.as_tensor(lab(args.interest_k), device=dev)
            self.interest_k = args.interest_k

    def p(self, sl: np.ndarray, g: dict) -> torch.Tensor:
        """p (B, S.N) пользователей users[sl] при параметрах g."""
        S, ub = self.S, self.users[sl]
        if self.name == 'own':
            return build_w(self.nbr, self.pos, [S.T[u] for u in ub], g['r'], S.N)
        if self.name == 'knn':
            W = build_p(self.knn[sl, :g['k']], S.T, self.nbr, self.pos, g['r'], S.N, S.dev)
            mass = W.sum(1, keepdim=True)
            assert (mass > 0).all(), 'ни у одного соседа нет ответов'
            return W / mass
        return self.p_T[g['M']][torch.as_tensor(sl, device=S.dev)]

    def interests(self, W: torch.Tensor, X: torch.Tensor, sl: np.ndarray, g: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Интересы: веса (B, m) и центры (B, m, d) в пространстве X."""
        if self.name != 'own':
            return interests(W, X, self.lab_int, self.interest_k)
        targets = [self.S.T[u] for u in self.users[sl]]
        fmax = max(len(t) for t in targets)
        wt = torch.zeros(len(targets), fmax, device=X.device)
        cen = torch.zeros(len(targets), fmax, X.shape[1], device=X.device)
        for b, t in enumerate(targets):
            wt[b, :len(t)] = 1.0 / len(t)
            cen[b, :len(t)] = F.normalize(X[self.nbr[[self.pos[int(x)] for x in t], :g['r']]].mean(1), dim=1)
        return wt, cen
