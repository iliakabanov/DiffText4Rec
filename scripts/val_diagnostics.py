"""
Диагностика val временного сплита: насколько история предсказывает, в какие тематические кластеры попадут ответы.

Каталог — сферический k-means по эмбеддингам товаров (C кластеров). Для пользователя val:
    распределение ответов A_u по кластерам (ответ i весит 1/|F_u|); история — гистограмма кластеров.
Предсказатели распределения кластеров ответа:
    популярность кластеров (среди ответов val), кластеры собственной истории,
    соседи — k самых похожих пользователей val по TF-IDF-гистограмме истории (без себя), среднее их A.
Метрики: масса предсказателя на кластерах своих ответов Σ_c A_uc·W_uc; hit@K — доля ответов, чей кластер в top-K
кластеров предсказателя; отдельно по новым товарам (нет в train). Плюс «моды» истории и повторы: ответ в кластере из
истории, того же автора, из той же серии (если переданы метаданные Books).

    python scripts/val_diagnostics.py --split data/processed/books_temporal --emb data/processed/books/qwen3-embedding-0.6b_text.pickle --books
    python scripts/val_diagnostics.py --split data/processed/toys_temporal --emb data/processed/toys/qwen3-embedding-0.6b_text.pickle
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parent.parent


def kmeans(X: torch.Tensor, C: int, it: int = 30, seed: int = 0) -> np.ndarray:
    g = torch.Generator(device=X.device).manual_seed(seed)
    cen = X[torch.randperm(len(X), generator=g, device=X.device)[:C]].clone()
    for _ in range(it):
        lab = (X @ cen.T).argmax(1)
        cen = torch.nn.functional.normalize(torch.zeros_like(cen).index_add_(0, lab, X) + 1e-9, dim=1)
    return (X @ cen.T).argmax(1).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', type=Path, required=True)
    ap.add_argument('--emb', type=Path, required=True)
    ap.add_argument('--C', type=int, nargs='+', default=[500, 1000])
    ap.add_argument('--k', type=int, nargs='+', default=[50, 200])
    ap.add_argument('--books', action='store_true', help='повторы автора и серии (data/processed/books, books_llm)')
    args = ap.parse_args()
    dev = torch.device('cuda')
    val = pd.read_pickle(args.split / 'val_data.df')
    train = pd.read_pickle(args.split / 'train_data.df')
    vocab = np.zeros(int(pd.read_pickle(args.split / 'data_statis.df')['item_num'].iloc[0]), dtype=bool)
    for s in train['seq']:
        vocab[s] = True
    vocab[train['next'].to_numpy()] = True
    hist = [np.asarray(s) for s in val['seq']]
    ans = [np.asarray(t) for t in val['targets']]
    U = len(val)
    E = torch.nn.functional.normalize(torch.tensor(pickle.load(open(args.emb, 'rb')), device=dev), dim=1)
    print(f'{args.split.name}: пользователей val {U:,}, товаров {len(E):,}; история медиана {np.median([len(h) for h in hist]):g}')

    for C in args.C:
        lab = kmeans(E, C)
        Hc, A, Anew = np.zeros((U, C)), np.zeros((U, C)), np.zeros((U, C))
        for u, (h, a) in enumerate(zip(hist, ans)):
            np.add.at(Hc[u], lab[h], 1.0 / len(h))
            np.add.at(A[u], lab[a], 1.0 / len(a))
        idf = np.log(U / (1 + (Hc > 0).sum(0)))
        R = torch.nn.functional.normalize(torch.tensor(Hc * idf, dtype=torch.float32, device=dev), dim=1)
        At = torch.tensor(A, dtype=torch.float32, device=dev)
        preds = {'популярность кластеров': np.tile(A.mean(0), (U, 1)), 'кластеры своей истории': Hc}
        for k in args.k:
            W = np.zeros((U, C), dtype=np.float32)
            for s in range(0, U, 2048):
                sim = R[s:s + 2048] @ R.T
                sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -1
                W[s:s + 2048] = At[sim.topk(k, 1).indices].mean(1).cpu().numpy()
            preds[f'соседи k={k}'] = W
        rows = []
        for name, W in preds.items():
            order = np.argsort(-W, 1)
            row = {'C': C, 'предсказатель': name, 'масса на своих ответах': float((A * W).sum(1).mean())}
            for K in (10, 50):
                top = order[:, :K]
                hit = [np.isin(lab[a], top[u]) for u, a in enumerate(ans)]
                row[f'hit@{K}'] = np.mean([h.mean() for h in hit])
                newh = [h[~vocab[a]] for h, a in zip(hit, ans) if (~vocab[a]).any()]
                row[f'hit@{K} новые'] = np.mean([h.mean() for h in newh])
            rows.append(row)
        pd.set_option('display.width', 250)
        df = pd.DataFrame(rows)
        base = df.iloc[0]
        for K in (10, 50):
            df[f'hit@{K} / попул.'] = df[f'hit@{K}'] / base[f'hit@{K}']
        print(df.round(3).to_string(index=False))
        n_cl = np.array([len(set(lab[h])) for h in hist])
        cover = [int((pd.Series(lab[h]).value_counts(normalize=True).cumsum() < 0.8).sum()) + 1 for h in hist]
        in_hist = np.mean([np.isin(lab[a], lab[h]).mean() for h, a in zip(hist, ans)])
        print(f'  C={C}: разных кластеров в истории медиана {np.median(n_cl):g}; на 80 % истории медиана '
              f'{np.median(cover):g} (q75 {np.quantile(cover, .75):g}); ответ в кластере из истории {in_hist:.1%}\n')

    if args.books:
        items = pd.read_parquet(ROOT / 'data/processed/books/items.parquet', columns=['parent_asin'])
        meta = pq.read_table(ROOT / 'data/processed/books_raw/meta.parquet', columns=['parent_asin', 'author']).to_pandas()
        llm = pd.DataFrame([json.loads(l) for l in open(ROOT / 'data/processed/books_llm/books.jsonl', encoding='utf-8')])
        it = items.merge(meta, on='parent_asin', how='left').merge(llm[['parent_asin', 'series', 'genre']], on='parent_asin', how='left')
        auth = it['author'].fillna('').str.lower().to_numpy()
        ser = it['series'].map(lambda s: ((s or {}).get('name') or '').lower() if isinstance(s, dict) else '').to_numpy()
        gen = it['genre'].fillna('').to_numpy()
        rep = lambda arr: np.mean([np.mean([arr[x] != '' and arr[x] in set(arr[h]) for x in a]) for h, a in zip(hist, ans)])
        print(f'Повторы: ответ того же автора, что в истории {rep(auth):.1%}; из серии, что была в истории {rep(ser):.1%}; '
              f'того же жанра DeepSeek, что в истории {rep(gen):.1%}')
        ng = np.array([len(set(gen[h]) - {""}) for h in hist])
        top_share = np.array([pd.Series(gen[h]).value_counts(normalize=True).iloc[0] for h in hist])
        print(f'Жанры истории: разных медиана {np.median(ng):g} (q75 {np.quantile(ng, .75):g}); доля главного жанра '
              f'медиана {np.median(top_share):.0%}; пользователей с ≥ 2 жанрами по ≥ 25 % истории '
              f'{np.mean([(pd.Series(gen[h]).value_counts(normalize=True) >= .25).sum() >= 2 for h in hist]):.1%}')


if __name__ == '__main__':
    main()
