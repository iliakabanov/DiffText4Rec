"""
Books: сколько данных остаётся при разных фильтрах — чтобы выбрать окно по времени и k-core до preprocess.

По кэшу scripts/books_raw.py: отзывы по годам; затем для каждого начала окна (до конца данных) — дедуп по
(user_id, parent_asin) (самое раннее), rating > 3, k-core с порогами (пользователь, товар). Печатает пользователей,
товары, взаимодействия, длину истории и долю товаров с категорией первого уровня (жанр) — для диагностики мод.

    python scripts/books_options.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent


def k_core(u: np.ndarray, i: np.ndarray, mu: int, mi: int):
    keep = np.ones(len(u), dtype=bool)
    for _ in range(200):
        cu = np.bincount(u[keep], minlength=u.max() + 1)
        ci = np.bincount(i[keep], minlength=i.max() + 1)
        new = keep & (cu[u] >= mu) & (ci[i] >= mi)
        if new.sum() == keep.sum():
            return keep
        keep = new
    raise RuntimeError('k-core не сошёлся')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', type=Path, default=ROOT / 'data/processed/books_raw')
    ap.add_argument('--starts', nargs='+', default=['2012-01-01', '2016-01-01', '2018-01-01', '2020-01-01'])
    ap.add_argument('--cores', nargs='+', default=['10,10', '15,5', '20,10', '20,20', '30,20'])
    args = ap.parse_args()
    t0 = time.time()
    df = pq.read_table(args.raw / 'reviews.parquet', read_dictionary=['user_id', 'parent_asin']).to_pandas()
    print(f'отзывов {len(df):,}, пользователей {df["user_id"].nunique():,}, книг {df["parent_asin"].nunique():,} '
          f'({time.time() - t0:.0f} с)')
    ts = pd.to_datetime(df['timestamp'], unit='ms')
    print('отзывов по годам:', ', '.join(f'{y}: {n / 1e6:.1f}M' for y, n in ts.dt.year.value_counts().sort_index().items()
                                        if y >= 2005))
    print(f'последний отзыв: {ts.max():%Y-%m-%d}; rating > 3: {(df["rating"] > 3).mean():.1%}')

    meta = pq.read_table(args.raw / 'meta.parquet', columns=['parent_asin', 'categories']).to_pandas()
    genre = meta.set_index('parent_asin')['categories'].str.split(' > ').str[1]

    df = df.sort_values('timestamp', kind='stable').drop_duplicates(['user_id', 'parent_asin'], keep='first')
    df = df[df['rating'] > 3]
    rows = []
    for start in args.starts:
        sub = df[df['timestamp'] >= pd.Timestamp(start).value // 10**6]
        u, i = sub['user_id'].cat.codes.to_numpy(), sub['parent_asin'].cat.codes.to_numpy()
        for core in args.cores:
            mu, mi = map(int, core.split(','))
            keep = k_core(u, i, mu, mi)
            s = sub[keep]
            n_u, n_i = s['user_id'].nunique(), s['parent_asin'].nunique()
            lens = s.groupby('user_id', observed=True).size()
            items = s['parent_asin'].astype(str).unique()
            g = genre.reindex(items)
            rows.append({'окно с': start, 'k-core (польз., книга)': core, 'пользователей': n_u, 'книг': n_i,
                         'взаимодействий': len(s), 'длина: медиана': lens.median(), 'длина: q90': lens.quantile(.9),
                         'жанр есть': g.notna().mean(), 'разных жанров': g.nunique()})
            print(f'  {start}, k-core {core}: польз. {n_u:,}, книг {n_i:,} ({time.time() - t0:.0f} с)', flush=True)
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == '__main__':
    main()
