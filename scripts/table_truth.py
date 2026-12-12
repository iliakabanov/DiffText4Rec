"""
Одна таблица «способ выдачи × (параметр распределения, размерность)» для одного варианта истинного распределения
следующего товара. Все способы — на всех пользователях val (или первых --users); выдача COSMOS по частотам — из готовой
оценки распределения (scripts/books_diffusion_p.py, --cosmos-p) на её пользователях, в таблице помечена «*».

Истинные распределения (--truth):
  own — смесь равномерных r-окрестностей собственных ответов (как scripts/val_ce_vs_sample.py):
        p(i | h) = (1/|F|) · Σ_{t ∈ F} (1/r) · [i ∈ N_r(t)], N_r(t) — r ближайших к t книг в полном пространстве Qwen;
        интерес — окрестность ответа, вес 1/|F|, центр — нормированное среднее её книг в S_d; параметр — r (--rs);
  knn — по соседям (как scripts/val_ce_vs_sample_knn.py): k ближайших пользователей val по истории (мешок кластеров
        k-means --sim-k, TF-IDF, косинус; сам пользователь исключён), их ответы в val (--source val) или последние 5 книг
        до отсечки (--source last5), сглаженные r ближайшими книгами; каждый сосед с весом 1/k; интересы — кластеры
        k-means (--interest-k) книг распределения; параметры — k (--ks) и r (--rs).
Способы и метрика (ожидаемый Recall@50, % от V*) — scripts/truth_tables.py. Всё в fp32.

    python scripts/books_diffusion_p.py --checkpoint best.pt                                    # 1 раз на чекпойнт COSMOS
    python scripts/table_truth.py --truth own --cosmos-p 1024=checkpoints/books_temporal/cosmos_text_z_mse/diffusion_p_best_M10000.npz
    python scripts/table_truth.py --truth knn --cosmos-p 1024=checkpoints/books_temporal/cosmos_text_z_mse/diffusion_p_best_M10000.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from truth_tables import IDEAL, ROOT, Setup, common_args, trained_R
from val_ce_vs_sample import build_w
from val_ce_vs_sample_diffp import dense_p
from val_ce_vs_sample_knn import build_p, history_vectors, interests

F = torch.nn.functional


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap)
    ap.set_defaults(users=0, freq_M=0)
    ap.add_argument('--truth', choices=['own', 'knn'], required=True)
    ap.add_argument('--rs', type=int, nargs='+', help='по умолчанию 5 25 100 500 (own) или 1 5 25 (knn)')
    ap.add_argument('--ks', type=int, nargs='+', default=[50, 200], help='число соседей (knn)')
    ap.add_argument('--source', choices=['val', 'last5'], default='val')
    ap.add_argument('--sim-k', type=int, default=500)
    ap.add_argument('--interest-k', type=int, default=200)
    ap.add_argument('--cosmos-p', nargs='*', default=[], help='D=путь к npz books_diffusion_p.py — выдача по частотам')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    rs = args.rs or ([5, 25, 100, 500] if args.truth == 'own' else [1, 5, 25])
    grid = [{'r': r} for r in rs] if args.truth == 'own' else [{'k': k, 'r': r} for k in args.ks for r in rs]

    T = [np.asarray(t) for t in pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')['targets']]
    users = np.arange(len(T)) if not args.users else np.arange(min(args.users, len(T)))
    S = Setup(args, users)
    torch.manual_seed(args.seed)

    # оценки распределения COSMOS для выдачи по частотам: D → (npz, {строка val: позиция в npz})
    freq = {}
    for spec in args.cosmos_p:
        d, path = spec.split('=', 1)
        z = np.load(path)
        prec = str(z['precision']) if 'precision' in z.files else 'не записана (старый файл; был bf16?)'
        freq[int(d)] = (z, {int(u): j for j, u in enumerate(z['users'])})
        print(f'частоты COSMOS d={d}: {path}, пользователей {len(z["users"])}, M = {int(z["M"]):,}, точность {prec}', flush=True)

    if args.truth == 'own':
        nbr, pos = S.neighbours(np.unique(np.concatenate([S.T[u] for u in users])), max(rs))
    else:
        src = S.T if args.source == 'val' else [np.asarray(s)[-5:] for s in S.seqs]
        lab_sim = np.load(ROOT / f'checkpoints/books_kmeans_c{args.sim_k}.npy')
        Hv = torch.as_tensor(history_vectors(S.seqs, lab_sim, args.sim_k), device=S.dev)
        kmax = max(args.ks)
        knn = np.empty((len(users), kmax), dtype=np.int64)
        for s in range(0, len(users), 2048):
            ut = torch.as_tensor(users[s:s + 2048], device=S.dev)
            sim = Hv[ut] @ Hv.T
            sim[torch.arange(len(ut), device=S.dev), ut] = -2                  # без самого себя
            knn[s:s + 2048] = sim.topk(kmax, 1).indices.cpu().numpy()
        nbr, pos = S.neighbours(np.unique(np.concatenate([src[n] for n in np.unique(knn)])), max(rs))
        lab_int = torch.as_tensor(np.load(ROOT / f'checkpoints/books_kmeans_c{args.interest_k}.npy'), device=S.dev)
    batches = iter(S.loader) if S.loader is not None else None

    rows = []
    for s in range(0, len(users), args.bs):
        sl = np.arange(s, min(s + args.bs, len(users)))
        ub = users[sl]
        tops = S.model_tops(next(batches)) if batches is not None else {}
        targets = [S.T[u] for u in ub]
        for g in grid:
            r = g['r']
            if args.truth == 'own':
                W = build_w(nbr, pos, targets, r, S.N)
            else:
                W = build_p(knn[sl, :g['k']], src, nbr, pos, r, S.N, S.dev)
            vstar = W.topk(50, 1).values.sum(1)
            res = dict(trained_R(W, tops))
            for d, X in S.X.items():
                if args.truth == 'own':
                    fmax = max(len(t) for t in targets)
                    wt = torch.zeros(len(ub), fmax, device=S.dev)
                    cen = torch.zeros(len(ub), fmax, d, device=S.dev)
                    for b, t in enumerate(targets):
                        wt[b, :len(t)] = 1.0 / len(t)
                        cen[b, :len(t)] = F.normalize(X[nbr[[pos[int(x)] for x in t], :r]].mean(1), dim=1)
                else:
                    wt, cen = interests(W, X, lab_int, args.interest_k)
                res.update({(m, d): v for m, v in S.ideal(W, X, wt, cen).items()})
            for d, (z, where) in freq.items():                                # частоты — только у пользователей npz
                have = [b for b, u in enumerate(ub) if int(u) in where]
                if have:
                    pf = dense_p(z, 'l2', np.array([where[int(ub[b])] for b in have]), S.N, S.dev)
                    top = pf.topk(50, 1).indices
                    v = torch.full((len(ub),), float('nan'), device=S.dev)
                    v[have] = W[have].gather(1, top).sum(1)
                    res[(f'COSMOS, частоты M = {int(z["M"]):,} (l2) *', d)] = v
            for (m, d), v in res.items():
                for b in range(len(ub)):
                    if not torch.isnan(v[b]):
                        rows.append({**g, 'способ': m, 'd': d, 'польз.': int(ub[b]), 'R': v[b].item(), 'V*': vstar[b].item()})
        if (s // args.bs) % 20 == 0 or sl[-1] + 1 == len(users):
            print(f'  {sl[-1] + 1:,}/{len(users):,}', flush=True)

    df = pd.DataFrame(rows)
    out = args.out or ROOT / f'checkpoints/books_table_truth_{args.truth}.csv'
    df.to_csv(out, index=False)
    df['% V*'] = df['R'] / df['V*'] * 100
    params = list(grid[0])
    dims = sorted(set(args.dims) | set(S.sasrec) | set(S.cosmos) | set(freq), reverse=True)
    order = list(IDEAL) + [m for m in dict.fromkeys(df['способ']) if m not in IDEAL]
    tab = df.groupby(['способ'] + params + ['d'])['% V*'].mean().unstack(params + ['d'])
    cols = pd.MultiIndex.from_tuples([tuple(g.values()) + (d,) for g in grid for d in dims], names=params + ['d'])
    tab = tab.reindex(index=order, columns=cols)
    vstar = df[df['способ'] == IDEAL[0]].groupby(params)['V*'].mean() * 100
    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 60)
    what = 'r-окрестности собственных ответов' if args.truth == 'own' else f'по соседям ({args.source})'
    print(f'\nИстинное распределение: {what}; пользователей {len(users):,}')
    print('V*, %: ' + ', '.join(f'{", ".join(f"{p} = {v}" for p, v in zip(params, key if isinstance(key, tuple) else (key,)))}: '
                                f'{val:.1f}' for key, val in vstar.items()))
    n_star = df[df['способ'].str.endswith('*')]['польз.'].nunique()
    print('Ожидаемый Recall@50, % от V*; «—» — нет чекпойнта этой размерности; '
          f'* — только на {n_star:,} пользователях оценки распределения COSMOS (books_diffusion_p.py)')
    print(tab.map(lambda v: '—' if pd.isna(v) else f'{v:.1f}').to_string())
    print(f'→ {out}')


if __name__ == '__main__':
    main()
