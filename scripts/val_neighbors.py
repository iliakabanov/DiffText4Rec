"""
Соседи по истории для каждого пользователя val (toys_temporal) и оценка распределения следующего товара ŵ по их ответам.

Сходство историй — «мешок кластеров»: каталог разбит сферическим k-means на C кластеров по Qwen-эмбеддингам (единичная
норма), история — гистограмма по кластерам с весами TF-IDF (idf по историям val), сходство — косинус гистограмм.
Не средний эмбеддинг истории: он стягивает моды (проверено на синтетике, scripts/synthetic_neighbor_w.py).
ŵ_i(h) = среднее по k соседям (без самого пользователя) от 1(i ∈ F_v)/|F_v| — доля ответов соседей на товар i.

Сохраняет checkpoints/val_neighbors/neighbors_C<C>.npz: nbr (U, K) и sim (U, K) — соседи по убыванию сходства,
labels — кластер товара. Печатает сводку и примеры пользователей (история, свои ответы, верх ŵ с названиями).

    python scripts/val_neighbors.py --examples 5
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

DATA = ROOT / 'data/processed/toys_temporal'
EMB = ROOT / 'data/processed/toys/qwen3-embedding-0.6b_text.pickle'
ITEMS = ROOT / 'data/processed/toys/items.parquet'


def spherical_kmeans(X: torch.Tensor, C: int, iters: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device=X.device).manual_seed(seed)
    cent = X[torch.randperm(len(X), generator=g, device=X.device)[:C]].clone()
    for _ in range(iters):
        lab = (X @ cent.T).argmax(1)
        new = torch.zeros_like(cent).index_add_(0, lab, X)
        empty = new.norm(dim=1) == 0
        new[empty] = X[torch.randint(len(X), (int(empty.sum()),), generator=g, device=X.device)]
        cent = torch.nn.functional.normalize(new, dim=1)
    return (X @ cent.T).argmax(1)


def title(text: str) -> str:
    first = text.split('\n', 1)[0]
    return first.removeprefix('title: ')[:80]


def neighbor_w(nbr: np.ndarray, targets: list[np.ndarray], n_items: int) -> np.ndarray:
    w = np.zeros(n_items)
    for v in nbr:
        t = targets[v]
        np.add.at(w, t, 1.0 / len(t))
    return w / len(nbr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--C', type=int, default=1000)
    ap.add_argument('--K', type=int, default=500, help='сколько соседей сохранить')
    ap.add_argument('--k-show', type=int, nargs='+', default=[20, 50, 200], help='k для сводки по ŵ')
    ap.add_argument('--examples', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.chdir(ROOT)
    dev = torch.device('cuda')

    val = pd.read_pickle(DATA / 'val_data.df')
    hist = [np.asarray(s) for s in val['seq']]
    targets = [np.asarray(t) for t in val['targets']]
    emb = torch.tensor(pickle.load(open(EMB, 'rb')), dtype=torch.float32, device=dev)
    N, U = emb.shape[0], len(val)
    labels = spherical_kmeans(torch.nn.functional.normalize(emb, dim=1), args.C, 30, args.seed).cpu().numpy()

    # TF-IDF гистограммы историй по кластерам
    H = np.zeros((U, args.C))
    for u, s in enumerate(hist):
        np.add.at(H[u], labels[s], 1.0)
    idf = np.log(U / (1 + (H > 0).sum(0)))
    R = torch.nn.functional.normalize(torch.tensor(H * idf, dtype=torch.float32, device=dev), dim=1)
    sim = R @ R.T
    sim.fill_diagonal_(-1.0)
    s_top, nbr = sim.topk(args.K, 1)
    nbr, s_top = nbr.cpu().numpy(), s_top.cpu().numpy()
    out = ROOT / 'checkpoints/val_neighbors'
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f'neighbors_C{args.C}.npz', nbr=nbr, sim=s_top, labels=labels, user_id=val['user_id'].to_numpy())

    print(f'пользователей {U}, товаров {N}, кластеров {args.C}; соседей сохранено {args.K} → {out}')
    print('сходство k-го соседа (медиана по пользователям): ' +
          ', '.join(f'{k}: {np.median(s_top[:, k - 1]):.3f}' for k in (1, 5, 20, 50, 200, args.K)))
    rows = []
    for k in args.k_show:
        neff, top50, rec, distinct = [], [], [], []
        for u in range(U):
            w = neighbor_w(nbr[u, :k], targets, N)
            p = w[w > 0]
            neff.append(1 / (p ** 2).sum())
            distinct.append(len(p))
            top = np.argsort(-w)[:50]
            top50.append(np.sort(p)[::-1][:50].sum())
            rec.append(np.isin(targets[u], top[w[top] > 0]).mean())
        rows.append({'k': k, 'разных товаров в ŵ': np.median(distinct), 'N_eff ŵ': np.median(neff),
                     'масса top-50 ŵ': np.mean(top50), 'Recall@50 top-50 по ŵ (по своим F_u)': np.mean(rec)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    items = pd.read_parquet(ITEMS)
    names = items['text'].map(title).to_numpy()
    rng = np.random.default_rng(args.seed)
    pick = rng.choice([u for u in range(U) if len(hist[u]) >= 8], args.examples, replace=False)
    for u in pick:
        print(f'\n{"=" * 110}\nпользователь {u}: история {len(hist[u])}, ответов {len(targets[u])}; '
              f'сходство соседей 1/20/50: {s_top[u, 0]:.2f}/{s_top[u, 19]:.2f}/{s_top[u, 49]:.2f}')
        print('  история (последние 8):')
        for i in hist[u][-8:]:
            print(f'    [{labels[i]:4d}] {names[i]}')
        print('  его ответы F_u:')
        w50 = neighbor_w(nbr[u, :50], targets, N)
        for i in targets[u]:
            print(f'    [{labels[i]:4d}] {names[i]}   ŵ(k=50) = {w50[i]:.3f}')
        print(f'  ŵ по 50 соседям: разных товаров {(w50 > 0).sum()}, верх 10:')
        for i in np.argsort(-w50)[:10]:
            print(f'    {w50[i]:.3f} [{labels[i]:4d}] {names[i]}')


if __name__ == '__main__':
    main()
