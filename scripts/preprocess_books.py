"""
Предобработка Amazon Reviews 2023 — Books (по кэшу scripts/books_raw.py), в формате data/processed/toys:

    1. отзывы с WINDOW_START (окно);
    2. издания → произведения: по checkpoints/books_works.parquet (scripts/books_editions.py, правила A и B) и,
       для остальных parent_asin, по правилу A — тот же нормализованный автор и название, что у произведения;
    3. дедуп по (user_id, произведение) — остаётся самый ранний отзыв;
    4. rating > RATING_THRESHOLD;
    5. k-core MIN_USER / MIN_ITEM по произведениям;
    6. у пользователя — последние MAX_SEQ_LEN взаимодействий.
Товар = произведение, его parent_asin — представитель (самое популярное издание из books_works).

Выход (data/processed/books):
    interactions.parquet — user_id, parent_asin, timestamp;
    items.parquet        — parent_asin, text (название + описание DeepSeek, scripts/books_item_texts.py), text_raw
                           (название, автор, категории, аннотация как есть); по убыванию числа взаимодействий,
                           номер строки = id товара;
    sequences.df, data_statis.df — как у Toys; сплит — scripts/split_temporal.py;
    qwen3-embedding-0.6b_text.pickle — эмбеддинги из data/processed/books_llm в порядке items.parquet;
    missing_llm.parquet  — товары без разметки DeepSeek (если есть: доразметить и доэмбеддить);
    preprocess.log.

    python scripts/preprocess_books.py
"""
from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from books_editions import anorm, tnorm, NO_MERGE   # noqa: E402
from preprocess import build_sequences              # noqa: E402

RAW = ROOT / 'data/processed/books_raw'
LLM_DIR = ROOT / 'data/processed/books_llm'
WORKS = ROOT / 'checkpoints/books_works.parquet'
OUT_DIR = ROOT / 'data/processed/books'
EMB_NAME = 'qwen3-embedding-0.6b_text.pickle'

WINDOW_START = '2012-01-01'
RATING_THRESHOLD = 3.0
MIN_USER, MIN_ITEM = 10, 10
MAX_SEQ_LEN = 50
RAW_TEXT_CHARS = 800

log = logging.getLogger('preprocess_books')


def step(name: str, df: pd.DataFrame, item_col: str = 'work') -> None:
    log.info(f'{name:<52s} строк {len(df):>11,} | пользователей {df["user_id"].nunique():>9,} | '
             f'товаров {df[item_col].nunique():>8,}')


def k_core(df: pd.DataFrame) -> pd.DataFrame:
    for it in range(1, 201):
        u = df['user_id'].cat.codes.to_numpy()
        i = df['work'].cat.codes.to_numpy()
        keep = (np.bincount(u)[u] >= MIN_USER) & (np.bincount(i)[i] >= MIN_ITEM)
        if keep.all():
            log.info(f'  k-core сошёлся за {it} итераций')
            return df
        df = df[keep].reset_index(drop=True)
        df['user_id'] = df['user_id'].cat.remove_unused_categories()
        df['work'] = df['work'].cat.remove_unused_categories()
    raise RuntimeError('k-core не сошёлся')


def edition_map(asins: pd.Index, meta: pd.DataFrame) -> pd.Series:
    """parent_asin → произведение: books_works для размеченных, правило A (автор + название) для остальных."""
    works = pd.read_parquet(WORKS)
    known = works.set_index('parent_asin')['work']
    m = meta.set_index('parent_asin').reindex(asins)
    key = m['author'].fillna('').map(anorm) + '|' + m['title'].fillna('').map(tnorm)
    ok = (m['author'].fillna('').map(anorm) != '') & ~m['title'].fillna('').str.contains(NO_MERGE)
    wk = works.merge(meta[['parent_asin', 'title', 'author']], left_on='work', right_on='parent_asin',
                     suffixes=('', '_w'))
    wkey = (wk['author'].fillna('').map(anorm) + '|' + wk['title'].fillna('').map(tnorm))
    key2work = pd.Series(wk['work'].to_numpy(), index=wkey).groupby(level=0).first()
    mapped = pd.Series(asins, index=asins)
    by_key = key[ok].map(key2work).dropna()
    mapped.loc[by_key.index] = by_key
    mapped.loc[known.index.intersection(asins)] = known.reindex(known.index.intersection(asins))
    n_known = len(known.index.intersection(asins))
    n_key = int((mapped != mapped.index).sum()) - int((known.reindex(known.index.intersection(asins)) != known.index.intersection(asins)).sum())
    log.info(f'Издания → произведения: из books_works {n_known:,} parent_asin, по правилу A дополнительно {n_key:,}')
    return mapped


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s', datefmt='%H:%M:%S',
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(OUT_DIR / 'preprocess.log', mode='w', encoding='utf-8')])
    log.info(f'WINDOW_START={WINDOW_START}, RATING_THRESHOLD={RATING_THRESHOLD}, k-core {MIN_USER}/{MIN_ITEM}, '
             f'MAX_SEQ_LEN={MAX_SEQ_LEN}; склейка изданий: {WORKS.relative_to(ROOT)} + правило A')

    df = pq.read_table(RAW / 'reviews.parquet', read_dictionary=['user_id', 'parent_asin']).to_pandas()
    step('0. все отзывы', df, 'parent_asin')
    df = df[df['timestamp'] >= pd.Timestamp(WINDOW_START).value // 10**6].reset_index(drop=True)
    step(f'1. окно с {WINDOW_START}', df, 'parent_asin')

    meta = pq.read_table(RAW / 'meta.parquet', columns=['parent_asin', 'title', 'author', 'categories', 'features']
                         ).to_pandas()
    asins = df['parent_asin'].cat.categories
    emap = edition_map(pd.Index(asins.astype(str)), meta)
    df['work'] = pd.Categorical(emap.reindex(df['parent_asin'].astype(str)).to_numpy())
    step('2. издания → произведения', df)

    df = df.sort_values(['user_id', 'timestamp'], kind='stable', ignore_index=True)
    df = df.drop_duplicates(['user_id', 'work'], keep='first', ignore_index=True)
    step('3. дедуп по (пользователь, произведение), самое раннее', df)
    df = df[df['rating'] > RATING_THRESHOLD].reset_index(drop=True)
    df['user_id'] = df['user_id'].cat.remove_unused_categories()
    df['work'] = df['work'].cat.remove_unused_categories()
    step(f'4. rating > {RATING_THRESHOLD:g}', df)
    df = k_core(df)
    step(f'5. k-core {MIN_USER}/{MIN_ITEM}', df)
    from_end = df.groupby('user_id', observed=True).cumcount(ascending=False)
    df = df[from_end < MAX_SEQ_LEN].reset_index(drop=True)
    step(f'6. последние {MAX_SEQ_LEN} взаимодействий', df)

    # товары по убыванию популярности; parent_asin = представитель произведения
    df = df[['user_id', 'work', 'timestamp']].rename(columns={'work': 'parent_asin'})
    df['user_id'] = df['user_id'].astype(str)
    df['parent_asin'] = df['parent_asin'].astype(str)
    pop = df['parent_asin'].value_counts(sort=False)
    order = pop.reset_index().rename(columns={'count': 'n'}).sort_values(['n', 'parent_asin'], ascending=[False, True])
    items = order[['parent_asin']].reset_index(drop=True)

    texts = pd.read_parquet(LLM_DIR / 'items_text.parquet')
    items = items.merge(texts, on='parent_asin', how='left')
    m = meta.set_index('parent_asin').reindex(items['parent_asin']).fillna('')
    items['text_raw'] = [f'title: {r.title}\nauthor: {r.author}\ncategories: {r.categories.removeprefix("Books > ")}'
                         f'\nfeatures: {r.features[:RAW_TEXT_CHARS]}' for r in m.itertuples()]
    missing = items['text'].isna()
    log.info(f'Товаров {len(items):,}; без разметки DeepSeek {missing.sum():,} '
             f'({df["parent_asin"].isin(items.loc[missing, "parent_asin"]).mean():.2%} взаимодействий)')
    if missing.any():
        items.loc[missing, ['parent_asin']].to_parquet(OUT_DIR / 'missing_llm.parquet', index=False)
    items['text'] = items['text'].fillna('')

    seq = build_sequences(df.sort_values(['user_id', 'timestamp'], kind='stable', ignore_index=True), items['parent_asin'])
    pq.write_table(__import__('pyarrow').Table.from_pandas(df, preserve_index=False), OUT_DIR / 'interactions.parquet')
    items.to_parquet(OUT_DIR / 'items.parquet', index=False)
    seq.to_pickle(OUT_DIR / 'sequences.df')
    pd.DataFrame({'seq_size': [int(seq['len_seq'].max())], 'item_num': [len(items)]}).to_pickle(OUT_DIR / 'data_statis.df')

    # эмбеддинги в порядке items.parquet
    emb = pickle.load(open(LLM_DIR / EMB_NAME, 'rb'))
    pos = pd.Series(np.arange(len(texts)), index=texts['parent_asin'])
    rows = pos.reindex(items['parent_asin']).to_numpy()
    out = np.zeros((len(items), emb.shape[1]), dtype=np.float32)
    have = ~np.isnan(rows.astype(float))
    out[have] = emb[rows[have].astype(int)]
    with open(OUT_DIR / EMB_NAME, 'wb') as f:
        pickle.dump(out, f)
    log.info(f'Эмбеддинги: {OUT_DIR.name}/{EMB_NAME} {out.shape}; нулевых строк (нет разметки) {(~have).sum():,}')

    lens = seq['len_seq']
    cnt = df['parent_asin'].value_counts()
    log.info('--- Итог ---')
    log.info(f'Пользователей {len(seq):,} | товаров {len(items):,} | взаимодействий {len(df):,} | '
             f'разреженность {1 - len(df) / (len(seq) * len(items)):.5%}')
    log.info(f'Длина последовательности: медиана {lens.median():g}, q90 {lens.quantile(.9):g}, max {lens.max()}, '
             f'среднее {lens.mean():.2f}; упираются в {MAX_SEQ_LEN}: {(lens == MAX_SEQ_LEN).mean():.1%}')
    log.info(f'Популярность товара: медиана {cnt.median():g}, q90 {cnt.quantile(.9):g}, max {cnt.max():,}; '
             f'top-1% товаров — {cnt.nlargest(max(1, len(cnt) // 100)).sum() / len(df):.1%} взаимодействий')
    log.info(f'Время: {pd.to_datetime(df["timestamp"].min(), unit="ms"):%Y-%m-%d} — '
             f'{pd.to_datetime(df["timestamp"].max(), unit="ms"):%Y-%m-%d}')


if __name__ == '__main__':
    main()
