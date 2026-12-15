"""
Обученные модели на «истинном» распределении следующего товара: ожидаемый Recall@50 их выдачи по p(· | h), % от V*.
Истины и пользователи — scripts/truths.py (первые --users test; own и knn — полный каталог, teacher — тёплый: выдача
моделей только среди тёплых товаров). Идеальные способы и R_max — scripts/val_best_vector.py на тех же пользователях;
сводные таблицы — scripts/truth_report.py.

Модели (scripts/truth_tables.py, всё в fp32), каждая в своём пространстве, в столбце своей размерности
(--sasrec / --cosmos D=конфиг[:чекпойнт]):
  SASRec                    — top-50 по model.retrieval_metric;
  COSMOS, 1 сэмпл (метрика) — 50 ближайших к непрерывному сэмплу по dot / cosine / l2 (среднее по --samples);
  COSMOS, 10 сэмплов × 5    — первые 10 сэмплов по 5 ближайших, без повторов (как eval COSMOS);
  COSMOS, частоты *         — 50 товаров с наибольшим счётчиком из готовой оценки распределения
                              (scripts/books_diffusion_p.py, --cosmos-p D=npz) — только на её пользователях; у teacher —
                              округление к тёплым (l2@warm).
Выход: checkpoints/books_truth/trained_<истина>_test<N>.csv — по пользователям.

    python scripts/table_truth.py --truth own --cosmos-p 1024=checkpoints/books_temporal/cosmos_text_z_mse/diffusion_p_best_M10000_test1000.npz
    python scripts/table_truth.py --truth teacher --cosmos-p 1024=checkpoints/books_temporal/cosmos_text_z_mse/diffusion_p_best_M10000_test1000.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from truth_tables import ROOT, Setup, common_args, trained_R
from truths import Truth, test_users, truth_args, warm_items
from val_ce_vs_sample_diffp import dense_p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap)
    ap.set_defaults(users=5000, freq_M=0, dims=[])
    truth_args(ap)
    ap.add_argument('--cosmos-p', nargs='*', default=[], help='D=путь к npz books_diffusion_p.py — выдача по частотам')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()

    users = test_users(args.users)
    S = Setup(args, users)                                                  # полный каталог: номера товаров — каталога
    torch.manual_seed(args.seed)
    truth = Truth(args, S, users, None)
    grid = truth.grid
    allowed = torch.as_tensor(warm_items(), device=S.dev) if args.truth == 'teacher' else None
    rounding = 'l2@warm' if args.truth == 'teacher' else 'l2'
    print(f'{args.truth}: пользователей test {len(users):,}; выдача {"среди тёплых" if allowed is not None else "по всему каталогу"}',
          flush=True)

    freq = {}                                                                # D → (npz, {строка val: позиция в npz})
    for spec in args.cosmos_p:
        d, path = spec.split('=', 1)
        z = np.load(path)
        assert f'{rounding}_ptr' in z.files, f'{path}: нет округления {rounding} (books_diffusion_p.py --roundings)'
        freq[int(d)] = (z, {int(u): j for j, u in enumerate(z['users'])})
        print(f'частоты COSMOS d={d}: {path}, пользователей {len(z["users"])}, M = {int(z["M"]):,}, '
              f'точность {z["precision"]}, округление {rounding}', flush=True)
    batches = iter(S.loader)

    rows = []
    for s in range(0, len(users), args.bs):
        sl = np.arange(s, min(s + args.bs, len(users)))
        ub = users[sl]
        tops = S.model_tops(next(batches), allowed)
        for g in grid:
            W = truth.p(sl, g)
            vstar = W.topk(50, 1).values.sum(1)
            res = dict(trained_R(W, tops))
            for d, (z, where) in freq.items():                                # частоты — только у пользователей npz
                have = [b for b, u in enumerate(ub) if int(u) in where]
                if have:
                    pf = dense_p(z, rounding, np.array([where[int(ub[b])] for b in have]), S.N, S.dev)
                    if allowed is not None:                                   # ничьи нулей — не среди новых товаров
                        pf[:, ~torch.isin(torch.arange(S.N, device=S.dev), allowed)] = -1
                    v = torch.full((len(ub),), float('nan'), device=S.dev)
                    v[have] = W[have].gather(1, pf.topk(50, 1).indices).sum(1)
                    res[(f'COSMOS, частоты M = {int(z["M"]):,} (l2) *', d)] = v
            for (m, d), v in res.items():
                for b in range(len(ub)):
                    if not torch.isnan(v[b]):
                        rows.append({**g, 'способ': m, 'd': d, 'польз.': int(ub[b]), 'R': v[b].item(), 'V*': vstar[b].item()})
        if (s // args.bs) % 20 == 0 or sl[-1] + 1 == len(users):
            print(f'  {sl[-1] + 1:,}/{len(users):,}', flush=True)

    df = pd.DataFrame(rows)
    out = args.out or ROOT / f'checkpoints/books_truth/trained_{args.truth}_test{len(users)}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    df['% V*'] = df['R'] / df['V*'] * 100
    params = list(grid[0])
    dims = sorted(set(S.sasrec) | set(S.cosmos) | set(freq), reverse=True)
    tab = df.groupby(['способ'] + params + ['d'], sort=False)['% V*'].mean().unstack(params + ['d'])
    cols = pd.MultiIndex.from_tuples([tuple(g.values()) + (d,) for g in grid for d in dims], names=params + ['d'])
    tab = tab.reindex(columns=cols)
    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 60)
    n_star = df[df['способ'].str.endswith('*')]['польз.'].nunique()
    print(f'\nОбученные модели, истина {args.truth}; пользователей {len(users):,}; ожидаемый Recall@50, % от V*; '
          f'«—» — нет чекпойнта; * — только на {n_star:,} пользователях оценки распределения COSMOS')
    print(tab.map(lambda v: '—' if pd.isna(v) else f'{v:.1f}').to_string())
    print(f'→ {out}')


if __name__ == '__main__':
    main()
