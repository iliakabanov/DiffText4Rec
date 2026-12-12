"""
Таблицы «способ выдачи × размерность» при истинном распределении — смесь равномерных r-окрестностей собственных
ответов пользователя (как scripts/val_ce_vs_sample.py):
  p(i | h) = (1/|F|) · Σ_{t ∈ F} (1/r) · [i ∈ N_r(t)],  N_r(t) — r ближайших к t книг в полном пространстве Qwen.
Интерес — окрестность одного ответа, вес 1/|F|, центр — нормированное среднее её книг в S_d.
Пользователи — 1000 пользователей val с ≥ 2 ответами, как основная группа val_ce_vs_sample.py.
Способы и метрика — scripts/truth_tables.py. Всё в fp32.

    python scripts/table_truth_own.py                                  # SASRec latest и COSMOS best при d = 1024
    python scripts/table_truth_own.py --rs 5 25 --sasrec 1024=configs/books_temporal/sasrec_text_std_cosine.yaml:best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from truth_tables import ROOT, Setup, common_args, report, trained_R
from val_ce_vs_sample import build_w

F = torch.nn.functional


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap)
    ap.add_argument('--rs', type=int, nargs='+', default=[5, 25, 100, 500])
    ap.add_argument('--out', type=Path, default=ROOT / 'checkpoints/books_table_truth_own.csv')
    args = ap.parse_args()

    import pandas as pd
    T = [np.asarray(t) for t in pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')['targets']]
    idx = np.flatnonzero([len(t) >= 2 for t in T])
    users = idx[np.random.default_rng(args.seed).choice(len(idx), min(args.users, len(idx)), replace=False)]
    S = Setup(args, users)
    torch.manual_seed(args.seed)
    nbr, pos = S.neighbours(np.unique(np.concatenate([S.T[u] for u in users])), max(args.rs))
    batches = iter(S.loader) if S.loader is not None else None

    rows = []
    for s in range(0, len(users), args.bs):
        ub = users[s:s + args.bs]
        targets = [S.T[u] for u in ub]
        tops = S.model_tops(next(batches)) if batches is not None else {}
        fmax = max(len(t) for t in targets)
        for r in args.rs:
            W = build_w(nbr, pos, targets, r, S.N)
            vstar = W.topk(50, 1).values.sum(1)
            res = {(m, d): v for (m, d), v in trained_R(W, tops).items()}
            wt = torch.zeros(len(ub), fmax, device=S.dev)
            for b, t in enumerate(targets):
                wt[b, :len(t)] = 1.0 / len(t)
            for d, X in S.X.items():
                cen = torch.zeros(len(ub), fmax, d, device=S.dev)
                for b, t in enumerate(targets):
                    cen[b, :len(t)] = F.normalize(X[nbr[[pos[int(x)] for x in t], :r]].mean(1), dim=1)
                res.update({(m, d): v for m, v in S.ideal(W, X, wt, cen).items()})
            for (m, d), v in res.items():
                for b in range(len(ub)):
                    rows.append({'r': r, 'способ': m, 'd': d, 'польз.': int(ub[b]), 'R': v[b].item(), 'V*': vstar[b].item()})
        print(f'  {min(s + args.bs, len(users))}/{len(users)}', flush=True)

    dims = sorted(set(args.dims) | set(S.sasrec) | set(S.cosmos), reverse=True)
    report(rows, ['r'], dims, args.out, 'Истинное распределение: r-окрестности собственных ответов')


if __name__ == '__main__':
    main()
