"""
Books val: выдача top-50 по распределению «по соседям» и её Recall@50 по собственным ответам пользователя.

Распределение — как в scripts/val_ce_vs_sample_knn.py: k ближайших пользователей val по истории (мешок кластеров
k-means --sim-k, TF-IDF, косинус; сам пользователь исключён), их книги сглажены r ближайшими книгами в полном
пространстве Qwen, каждый сосед с весом 1/k. Книги соседей — два варианта:
  ответы в val      — их книги после отсечки (подглядывание: тот же будущий период, что и ответы пользователя);
  последние 5 книг  — их последние 5 книг истории до отсечки (честно: только прошлое).
Выдача — 50 книг с наибольшей вероятностью; равные вероятности (в том числе нули) — группа равных, Recall —
матожидание по случайному порядку внутри неё (src/frequencies.tie_averaged_metrics). Книги истории не исключаются
(как eval.exclude_seen: false у SASRec).

    python scripts/val_knn_recall.py [--ks 10 50 200] [--rs 1 5 25 50] [--users 1000]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from frequencies import tie_averaged_metrics                                   # noqa: E402
from val_ce_vs_sample_knn import build_p, history_vectors                      # noqa: E402

F = torch.nn.functional


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ks', type=int, nargs='+', default=[10, 50, 200])
    ap.add_argument('--rs', type=int, nargs='+', default=[1, 5, 25, 50])
    ap.add_argument('--users', type=int, default=1000)
    ap.add_argument('--sim-k', type=int, default=500)
    ap.add_argument('--last', type=int, default=5, help='сколько последних книг истории соседа в честном варианте')
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    seqs = list(val['seq'])
    T = [np.asarray(t) for t in val['targets']]
    U = len(T)
    sources = {'ответы соседей в val (подглядывание)': T,
               f'последние {args.last} книг соседей (честно)': [np.asarray(s)[-args.last:] for s in seqs]}

    users = np.random.default_rng(args.seed).choice(U, min(args.users, U), replace=False)
    lab = np.load(ROOT / f'checkpoints/books_kmeans_c{args.sim_k}.npy')
    Hv = torch.as_tensor(history_vectors(seqs, lab, args.sim_k), device=dev)
    ut = torch.as_tensor(users, device=dev)
    sim = Hv[ut] @ Hv.T
    sim[torch.arange(len(users), device=dev), ut] = -2
    knn = sim.topk(max(args.ks), 1).indices.cpu().numpy()

    E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                     dtype=torch.float32, device=dev)
    N = E.shape[0]
    Xfull = F.normalize(E - E.mean(0), dim=1)
    need = np.unique(np.concatenate([np.concatenate([src[n] for n in knn.ravel()]) for src in sources.values()]))
    pos = {int(x): i for i, x in enumerate(need)}
    nt = torch.as_tensor(need, device=dev)
    nbr = torch.cat([(Xfull[nt[s:s + 1024]] @ Xfull.T).topk(max(args.rs), 1).indices for s in range(0, len(need), 1024)])

    tmax = max(len(t) for t in T)
    tgt = torch.full((len(users), tmax), -1, dtype=torch.long, device=dev)
    for b, u in enumerate(users):
        tgt[b, :len(T[u])] = torch.as_tensor(T[u], device=dev)

    rows = []
    for name, src in sources.items():
        for k in args.ks:
            for r in args.rs:
                rec = []
                for s in range(0, len(users), args.bs):
                    sl = slice(s, min(s + args.bs, len(users)))
                    W = build_p(knn[sl, :k], src, nbr, pos, r, N, dev)
                    rec.append(tie_averaged_metrics(W, tgt[sl], (50,))['Recall@50'])
                rows.append({'книги соседей': name, 'соседей k': k, 'сглаживание r': r,
                             'Recall@50, %': float(torch.cat(rec).nanmean()) * 100})
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    for name, x in df.groupby('книги соседей', sort=False):
        print(f'\n=== {name}: Recall@50 по своим ответам, % ({len(users)} польз.)')
        print(x.pivot(index='соседей k', columns='сглаживание r', values='Recall@50, %').round(2).to_string())


if __name__ == '__main__':
    main()
