"""
Таблицы «способ выдачи × размерность» при истинном распределении — по соседям (как scripts/val_ce_vs_sample_knn.py):
k ближайших пользователей val по истории (мешок кластеров k-means --sim-k, TF-IDF, косинус; сам пользователь
исключён), их ответы в val (--source val) или последние 5 книг до отсечки (--source last5), сглаженные r ближайшими
книгами в полном пространстве Qwen; каждый сосед с весом 1/k.
Интересы — кластеры k-means (--interest-k) книг распределения: вес — их масса, центр — p-взвешенное среднее в S_d.
Пользователи — 1000 случайных пользователей val, как в val_ce_vs_sample_knn.py.
Способы и метрика — scripts/truth_tables.py. Всё в fp32.

    python scripts/table_truth_knn.py                                  # SASRec latest и COSMOS best при d = 1024
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from truth_tables import ROOT, Setup, common_args, report, trained_R
from val_ce_vs_sample_knn import build_p, history_vectors, interests


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap)
    ap.add_argument('--ks', type=int, nargs='+', default=[50, 200], help='число соседей')
    ap.add_argument('--rs', type=int, nargs='+', default=[1, 5, 25], help='сглаживание')
    ap.add_argument('--source', choices=['val', 'last5'], default='val')
    ap.add_argument('--sim-k', type=int, default=500)
    ap.add_argument('--interest-k', type=int, default=200)
    ap.add_argument('--out', type=Path, default=ROOT / 'checkpoints/books_table_truth_knn.csv')
    args = ap.parse_args()

    T = [np.asarray(t) for t in pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')['targets']]
    users = np.random.default_rng(args.seed).choice(len(T), min(args.users, len(T)), replace=False)
    S = Setup(args, users)
    torch.manual_seed(args.seed)
    src = S.T if args.source == 'val' else [np.asarray(s)[-5:] for s in S.seqs]

    lab_sim = np.load(ROOT / f'checkpoints/books_kmeans_c{args.sim_k}.npy')
    Hv = torch.as_tensor(history_vectors(S.seqs, lab_sim, args.sim_k), device=S.dev)
    ut = torch.as_tensor(users, device=S.dev)
    sim = Hv[ut] @ Hv.T
    sim[torch.arange(len(users), device=S.dev), ut] = -2
    knn = sim.topk(max(args.ks), 1).indices.cpu().numpy()
    nbr, pos = S.neighbours(np.unique(np.concatenate([src[n] for n in knn.ravel()])), max(args.rs))
    lab_int = torch.as_tensor(np.load(ROOT / f'checkpoints/books_kmeans_c{args.interest_k}.npy'), device=S.dev)
    batches = iter(S.loader) if S.loader is not None else None

    rows = []
    for s in range(0, len(users), args.bs):
        sl = np.arange(s, min(s + args.bs, len(users)))
        tops = S.model_tops(next(batches)) if batches is not None else {}
        for k in args.ks:
            for r in args.rs:
                W = build_p(knn[sl, :k], src, nbr, pos, r, S.N, S.dev)
                vstar = W.topk(50, 1).values.sum(1)
                res = dict(trained_R(W, tops))
                for d, X in S.X.items():
                    wt, cen = interests(W, X, lab_int, args.interest_k)
                    res.update({(m, d): v for m, v in S.ideal(W, X, wt, cen).items()})
                for (m, d), v in res.items():
                    for b in range(len(sl)):
                        rows.append({'соседей k': k, 'r': r, 'способ': m, 'd': d, 'польз.': int(users[sl[b]]),
                                     'R': v[b].item(), 'V*': vstar[b].item()})
        print(f'  {sl[-1] + 1}/{len(users)}', flush=True)

    dims = sorted(set(args.dims) | set(S.sasrec) | set(S.cosmos), reverse=True)
    report(rows, ['соседей k', 'r'], dims, args.out, f'Истинное распределение: по соседям ({args.source})')


if __name__ == '__main__':
    main()
