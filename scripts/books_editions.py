"""
Books: склейка изданий одной книги в «произведения» (work) — до preprocess.

В Amazon Reviews 2023 parent_asin объединяет не все издания: одна книга бывает несколькими товарами (твёрдая и мягкая
обложка, Kindle, аудио). Правила склейки (объединение по связности):
    A — одинаковые нормализованный автор и нормализованное полное название (без пометок издания: «A Novel»,
        «Hardcover», «Large Print», «(… Edition)»…, но с номером тома);
    B — эмбеддинги описаний (Qwen по описаниям DeepSeek) с косинусом ≥ --cos и тот же нормализованный автор, если
        номера томов не противоречат (номер из названия или из разметки серии DeepSeek).
Не склеиваются адаптации и сборники: graphic novel, manga, box set, collection, omnibus, «Books 1-3» и т. п.
Представитель произведения — издание с наибольшим числом взаимодействий (окно 2012, rating > 3, k-core 10/10).

Выход: checkpoints/books_works.parquet — parent_asin, work (parent_asin представителя), rule (A / B / AB / пусто).
Печатает сводку и случайные склейки для проверки глазами.

    python scripts/books_editions.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parent.parent
ITEMS = ROOT / 'data/processed/books_llm/items_text.parquet'
EMB = ROOT / 'data/processed/books_llm/qwen3-embedding-0.6b_text.pickle'
LLM = ROOT / 'data/processed/books_llm/books.jsonl'
META = ROOT / 'data/processed/books_raw/meta.parquet'
COUNTS = ROOT / 'checkpoints/books_dup_keys.parquet'            # n — взаимодействий у издания
OUT = ROOT / 'checkpoints/books_works.parquet'

EDITION = (r"\b(a novel|novel|hardcover|paperback|kindle edition|mass market|illustrated edition|illustrated|"
           r"deluxe edition|anniversary edition|special edition|collector'?s edition|unabridged|abridged|reprint|"
           r"large print|movie tie-in|edition|reissue|annotated)\b")
NO_MERGE = re.compile(r"graphic novel|manga|box(ed)? set|boxset|collection|omnibus|bundle|complete series|"
                      r"books? \d+\s*[-–&]\s*\d+|#\d+\s*[-–]\s*\d+|\b\d+\s*books? in 1\b|trilogy set|series set", re.I)
NUM = re.compile(r"(?:book|volume|vol\.?|#|part)\s*(\d+)|,\s*(\d+)\s*\)", re.I)
WORDNUM = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}


def tnorm(t: str) -> str:
    t = (t or '').lower()
    t = re.sub(r"[\(\[][^)\]]*(edition|novel|tie-in|print|deluxe|reissue|illustrated|anniversary)[^)\]]*[\)\]]", ' ', t)
    t = re.sub(EDITION, ' ', t)
    t = re.sub(r'[^a-z0-9 ]+', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def anorm(a: str) -> str:
    return re.sub(r'[^a-z]+', '', (a or '').lower())


def volume(title: str, series: dict) -> int | None:
    """Номер тома: из разметки серии DeepSeek, иначе из названия («Book 3», «(Series, 3)», «Book Three»)."""
    n = (series or {}).get('number')
    if isinstance(n, int):
        return n
    m = NUM.search(title or '')
    if m:
        return int(m.group(1) or m.group(2))
    m = re.search(r'\bbook (' + '|'.join(WORDNUM) + r')\b', (title or '').lower())
    return WORDNUM[m.group(1)] if m else None


class DSU:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cos', type=float, default=0.95)
    ap.add_argument('--show', type=int, default=25, help='сколько склеек каждого вида показать')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    items = pd.read_parquet(ITEMS)[['parent_asin']]
    llm = pd.DataFrame([json.loads(l) for l in open(LLM, encoding='utf-8')])[['parent_asin', 'series', 'genre']]
    meta = pq.read_table(META, columns=['parent_asin', 'title', 'author', 'subtitle']).to_pandas()
    df = items.merge(llm, on='parent_asin', how='left').merge(meta, on='parent_asin', how='left')
    df = df.merge(pd.read_parquet(COUNTS)[['parent_asin', 'n']], on='parent_asin', how='left')
    df['n'] = df['n'].fillna(0).astype(int)
    df['author_n'] = df['author'].map(anorm)
    df['title_n'] = df['title'].map(tnorm)
    df['vol'] = [volume(t, s) for t, s in zip(df['title'], df['series'])]
    df['blocked'] = df['title'].fillna('').str.contains(NO_MERGE)
    N = len(df)
    ok = (df['author_n'] != '') & ~df['blocked']

    # правило A
    pairs_a = set()
    for _, ix in df[ok].groupby(['author_n', 'title_n']).indices.items():
        ix = df[ok].index[ix]
        pairs_a |= {(int(min(a, b)), int(max(a, b))) for a in ix for b in ix if a < b}

    # правило B
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    E = torch.nn.functional.normalize(torch.tensor(pickle.load(open(EMB, 'rb')), device=dev), dim=1)
    author = df['author_n'].to_numpy()
    vol = df['vol'].to_numpy()
    okv = ok.to_numpy()
    pairs_b = set()
    for s in range(0, N, 4096):
        sim = E[s:s + 4096] @ E.T
        rows, cols = torch.nonzero(sim >= args.cos, as_tuple=True)
        for i, j in zip((rows + s).tolist(), cols.tolist()):
            if i >= j or not (okv[i] and okv[j]) or author[i] != author[j]:
                continue
            if vol[i] is not None and vol[j] is not None and vol[i] != vol[j]:
                continue
            pairs_b.add((i, j))

    dsu = DSU(N)
    for i, j in pairs_a | pairs_b:
        dsu.union(i, j)
    root = np.array([dsu.find(i) for i in range(N)])
    df['root'] = root
    rep = df.sort_values('n', ascending=False).drop_duplicates('root').set_index('root')['parent_asin']
    df['work'] = df['root'].map(rep)
    in_a = {i for p in pairs_a for i in p}
    in_b = {i for p in pairs_b for i in p}
    df['rule'] = ['AB' if (i in in_a and i in in_b) else 'A' if i in in_a else 'B' if i in in_b else ''
                  for i in range(N)]
    df[['parent_asin', 'work', 'rule']].to_parquet(OUT, index=False)

    size = df.groupby('work').size()
    W = df['n'].sum()
    merged = df[df['work'].map(size) > 1]
    print(f'книг {N:,} → произведений {df["work"].nunique():,} (склеено {N - df["work"].nunique():,} товаров, '
          f'{(N - df["work"].nunique()) / N:.1%}); пар по правилу A {len(pairs_a):,}, B {len(pairs_b):,}, '
          f'общих {len(pairs_a & pairs_b):,}; не склеиваются (сборники, адаптации) {df["blocked"].sum():,}')
    print(f'книг в склеенных группах {len(merged):,}; их взаимодействий {merged["n"].sum() / W:.1%}; '
          f'размер группы: {size[size > 1].value_counts().sort_index().to_dict()}')
    print(f'жанр DeepSeek одинаков внутри группы: {merged.groupby("work")["genre"].nunique().eq(1).mean():.0%}')

    rng = np.random.default_rng(args.seed)

    def show(title, works):
        print(f'\n=== {title}')
        for w in works:
            g = df[df['work'] == w].sort_values('n', ascending=False)
            print(f'  [{"/".join(sorted(set(g["rule"])))}] {g["author"].iloc[0]}')
            for _, r in g.iterrows():
                print(f'      n={r.n:4d}  {str(r.title)[:75]}  — {str(r.subtitle)[:30]}')

    only_b = merged.groupby('work')['rule'].agg(lambda s: set(s) == {'B'})
    with_a = merged.groupby('work')['rule'].agg(lambda s: bool(set(s) & {'A', 'AB'}))
    big = size[size >= 5].index
    show(f'случайные склейки с правилом A ({args.show})', rng.choice(with_a[with_a].index, min(args.show, with_a.sum()), replace=False))
    show(f'случайные склейки только по эмбеддингу, правило B ({args.show})', rng.choice(only_b[only_b].index, min(args.show, only_b.sum()), replace=False))
    show(f'самые большие группы (≥ 5 изданий), до 5', big[:5])


if __name__ == '__main__':
    main()
