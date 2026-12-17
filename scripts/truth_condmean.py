"""
Условное среднее E[e | h] как вектор выдачи — идеальная x0-модель за один шаг (оптимальный MSE-денойзер на самом шумном
шаге выдаёт E[x_0 | h]): v = Σ_i p(i | h) e_i в S_d, выдача — 50 ближайших, R(v) = масса p в них. Те же пользователи,
истины и пространства, что в scripts/val_best_vector.py; рядом — средние по его CSV (сэмпл, v_CE, R_max, V*) при тех же
параметрах, и всё в долях V*.

    python scripts/truth_condmean.py --truth own --rs 25
    python scripts/truth_condmean.py --truth knn --ks 50 --rs 5
    python scripts/truth_condmean.py --truth teacher --Ms all          # логиты учителя: checkpoints/books_truth/teacher_p.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from truth_tables import K_TOP, ROOT, Setup, common_args       # noqa: E402
from truths import Truth, catalog_items, test_users, truth_args  # noqa: E402

PARAM = {'own': ['r'], 'knn': ['k', 'r'], 'teacher': ['M']}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap)
    ap.set_defaults(users=5000, sasrec=[], cosmos=[], dims=[1024, 256, 64, 16])
    truth_args(ap)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    users = test_users(args.users)
    items = catalog_items(args.truth)
    S = Setup(args, users, items)
    truth = Truth(args, S, users, items)
    rows = []
    for s in range(0, len(users), args.bs):
        sl = np.arange(s, min(s + args.bs, len(users)))
        for g in truth.grid:
            W = truth.p(sl, g)
            vstar = W.topk(K_TOP, 1).values.sum(1)
            for d in args.dims:
                X = S.X[d]
                v = F.normalize(W @ X, dim=1)                                          # E[e | h] (направление)
                top = (v @ X.T).topk(K_TOP, 1).indices
                r = W.gather(1, top).sum(1)
                for b, u in enumerate(users[sl]):
                    rows.append({**g, 'd': d, 'польз.': int(u), 'V*': float(vstar[b]), 'R(E[e|h])': float(r[b])})
    cm = pd.DataFrame(rows)

    keys = PARAM[args.truth] + ['d', 'польз.']
    bv = pd.read_csv(ROOT / f'checkpoints/books_truth/best_vector_{args.truth}_test{args.users}.csv')
    for k in PARAM[args.truth]:
        bv[k] = bv[k].astype(str)
        cm[k] = cm[k].astype(str)
    m = cm.merge(bv[keys + ['V*', 'R(v_CE)', 'R_max', 'E R(сэмпл)', 'E R(центры)']], on=keys, suffixes=('', ' CSV'))
    assert len(m) == len(cm), f'не нашлись строки CSV: {len(m)} из {len(cm)}'
    assert np.allclose(m['V*'], m['V* CSV'], atol=1e-4), 'V* не совпало с CSV: другая истина или пользователи'
    cols = {'E R(сэмпл)': 'один сэмпл', 'R(E[e|h])': 'условное среднее', 'R(v_CE)': 'v_CE', 'R_max': 'R_max',
            'V*': 'V*'}
    g = m.groupby(PARAM[args.truth] + ['d'], sort=False)
    raw = g[list(cols)].mean().rename(columns=cols)
    share = g.apply(lambda x: pd.Series({c: 100 * x[k].mean() / x['V*'].mean() for k, c in cols.items()}),
                    include_groups=False)
    pd.set_option('display.width', 200)
    print(f'\n=== {args.truth}: R(v), средние по {len(users):,} пользователям (масса p в выдаче из 50)')
    print(raw.round(4).to_string())
    print(f'\n=== {args.truth}: в % от V*')
    print(share.round(1).to_string())


if __name__ == '__main__':
    main()
