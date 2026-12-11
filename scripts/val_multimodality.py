"""
Многомодален ли таргет val и есть ли «между» модами нерелевантные товары (books_temporal, Qwen-эмбеддинги).

1. Пользователи с ≥ 2 ответами: попарные косинусы ответов против ориентиров (случайные пары книг, соседние книги
   истории, пары из одной серии, пары из одного кластера); моды — компоненты связности ответов по порогу τ
   (τ = 20-й перцентиль косинуса пар одной серии: «одна мода» с запасом); жанры DeepSeek среди ответов.
2. Пользователи с ≥ 2 модами, пара ответов (a, b) из разных мод: биссектриса m = норм(a + b); «между» — книги
   каталога, у которых ⟨m, e⟩ ≥ min(⟨m, a⟩, ⟨m, b⟩); их число и релевантность (кластер или жанр из истории/ответов
   пользователя); ориентир — случайные пары книг с тем же косинусом, и пары ответов из одной моды.
   Цена усреднения (оракул по своим ответам): Recall@50 по F_u для запроса «нормированное среднее ответов» против
   «центры двух крупнейших мод, по 25 мест» и «по 10 мест на каждый ответ».

    python scripts/val_multimodality.py
"""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / 'data/processed/books_temporal'
EMB = ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle'
dev = torch.device('cuda')
rng = np.random.default_rng(0)


def kmeans(X, C, it=30, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    cen = X[torch.randperm(len(X), generator=g, device=dev)[:C]].clone()
    for _ in range(it):
        lab = (X @ cen.T).argmax(1)
        cen = torch.nn.functional.normalize(torch.zeros_like(cen).index_add_(0, lab, X) + 1e-9, dim=1)
    return (X @ cen.T).argmax(1).cpu().numpy()


def components(S: np.ndarray, tau: float) -> list[list[int]]:
    n, comp = len(S), list(range(len(S)))
    def f(x):
        while comp[x] != x:
            comp[x] = comp[comp[x]]
            x = comp[x]
        return x
    for i in range(n):
        for j in range(i + 1, n):
            if S[i, j] >= tau:
                comp[f(i)] = f(j)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(i)
    return sorted(groups.values(), key=len, reverse=True)


def q(x, ps=(10, 25, 50, 75, 90)):
    return ' / '.join(f'{np.percentile(x, p):.2f}' for p in ps)


def main() -> None:
    val = pd.read_pickle(SPLIT / 'val_data.df')
    E = torch.nn.functional.normalize(torch.tensor(pickle.load(open(EMB, 'rb')), device=dev), dim=1)
    N = len(E)
    items = pd.read_parquet(ROOT / 'data/processed/books/items.parquet', columns=['parent_asin'])
    llm = pd.DataFrame([json.loads(l) for l in open(ROOT / 'data/processed/books_llm/books.jsonl', encoding='utf-8')])
    it = items.merge(llm[['parent_asin', 'genre', 'series']], on='parent_asin', how='left')
    genre = it['genre'].fillna('').to_numpy()
    series = it['series'].map(lambda s: re.sub(r'[^a-z0-9]+', ' ', ((s or {}).get('name') or '').lower()).strip()
                              if isinstance(s, dict) else '').to_numpy()
    lab = kmeans(E, 500)
    hist = [np.asarray(s) for s in val['seq']]
    ans = [np.asarray(t) for t in val['targets']]
    multi = [u for u, a in enumerate(ans) if len(a) >= 2]
    print(f'пользователей val {len(val):,}; с ≥ 2 ответами {len(multi):,} ({len(multi) / len(val):.0%})')

    # --- ориентиры для косинуса
    def pair_cos(i, j):
        return (E[torch.as_tensor(i, device=dev)] * E[torch.as_tensor(j, device=dev)]).sum(1).cpu().numpy()
    ri, rj = rng.integers(0, N, 200_000), rng.integers(0, N, 200_000)
    ref = {'случайные пары книг': pair_cos(ri, rj)}
    ci, cj = [], []
    long_hist = [h for h in hist if len(h) >= 2]
    for h in rng.choice(len(long_hist), 20000, replace=False):
        h = long_hist[h]
        k = rng.integers(0, len(h) - 1)
        ci.append(h[k]); cj.append(h[k + 1])
    ref['соседние книги истории'] = pair_cos(ci, cj)
    by_series = pd.Series(np.arange(N))[series != ''].groupby(series[series != '']).apply(list)
    by_series = [v for v in by_series if len(v) >= 2]
    si, sj = zip(*[tuple(rng.choice(v, 2, replace=False)) for v in rng.choice(np.array(by_series, dtype=object), 20000)])
    ref['пары одной серии'] = pair_cos(si, sj)
    by_cl = pd.Series(np.arange(N)).groupby(lab).apply(list)
    ki, kj = zip(*[tuple(rng.choice(v, 2, replace=False)) for v in rng.choice(np.array(list(by_cl), dtype=object), 20000)])
    ref['пары одного кластера'] = pair_cos(ki, kj)
    tau = float(np.percentile(ref['пары одной серии'], 20))

    # --- косинусы ответов
    ans_pairs, n_modes, top_share, n_genres, comps = [], [], [], [], {}
    for u in multi:
        a = ans[u]
        S = (E[torch.as_tensor(a, device=dev)] @ E[torch.as_tensor(a, device=dev)].T).cpu().numpy()
        ans_pairs += list(S[np.triu_indices(len(a), 1)])
        c = components(S, tau)
        comps[u] = c
        n_modes.append(len(c))
        top_share.append(len(c[0]) / len(a))
        n_genres.append(len(set(genre[a]) - {''}))
    ref['ответы одного пользователя'] = np.array(ans_pairs)
    print('\n=== 1. Косинус пар (перцентили 10 / 25 / 50 / 75 / 90)')
    for k, v in ref.items():
        print(f'  {k:28s} {q(v)}')
    n_modes, top_share, n_genres = map(np.array, (n_modes, top_share, n_genres))
    print(f'\nпорог одной моды τ = {tau:.2f} (20-й перцентиль пар одной серии)')
    print(f'  мод у пользователя: ' + ', '.join(f'{k}: {np.mean(n_modes == k):.0%}' for k in range(1, 6))
          + f'; ≥ 2 мод у {np.mean(n_modes >= 2):.0%}')
    for L in (2, 3, 4, 5):
        sel = np.array([len(ans[u]) == L for u in multi])
        print(f'    |F_u| = {L} ({sel.sum():,} польз.): ≥ 2 мод {np.mean(n_modes[sel] >= 2):.0%}, '
              f'доля крупнейшей моды медиана {np.median(top_share[sel]):.2f}')
    print(f'  разных жанров DeepSeek среди ответов: ' + ', '.join(f'{k}: {np.mean(n_genres == k):.0%}' for k in range(1, 6)))

    # --- 2. «Между» модами
    print('\n=== 2. Что лежит между модами (пользователи с ≥ 2 модами, пара из двух крупнейших мод)')
    mm = [u for u in multi if len(comps[u]) >= 2]
    rows = []
    for u in mm:
        c = comps[u]
        a_, b_ = ans[u][c[0][0]], ans[u][c[1][0]]
        rows.append((u, a_, b_))
    # пары из одной моды — ориентир «рядом»
    same = []
    for u in multi:
        c = comps[u]
        if len(c[0]) >= 2:
            same.append((u, ans[u][c[0][0]], ans[u][c[0][1]]))

    def between(pairs, relevance=True):
        nb, rel_cl, rel_g, coss = [], [], [], []
        for s in range(0, len(pairs), 1024):
            chunk = pairs[s:s + 1024]
            A = E[torch.as_tensor([p[1] for p in chunk], device=dev)]
            B = E[torch.as_tensor([p[2] for p in chunk], device=dev)]
            m = torch.nn.functional.normalize(A + B, dim=1)
            thr = torch.minimum((m * A).sum(1), (m * B).sum(1))
            sc = m @ E.T
            # сами a и b из-за округления могут оказаться чуть ниже порога — вычитаем только тех, кто выше
            ab = torch.stack([(m * A).sum(1), (m * B).sum(1)], 1)
            cnt = ((sc >= thr[:, None]).sum(1) - (ab >= thr[:, None]).sum(1)).clamp(min=0)
            nb += cnt.cpu().tolist()
            coss += (A * B).sum(1).cpu().tolist()
            if relevance:
                top = sc.topk(202, 1).indices.cpu().numpy()
                for (u, a_, b_), t, k in zip(chunk, top, cnt.cpu().numpy()):
                    t = [x for x in t if x not in (a_, b_)][:max(int(k), 0)][:200]
                    if not t:
                        continue
                    own = np.concatenate([hist[u], ans[u]])
                    rel_cl.append(np.isin(lab[t], lab[own]).mean())
                    rel_g.append(np.isin(genre[t], genre[own]).mean())
        return np.array(nb), np.array(rel_cl), np.array(rel_g), np.array(coss)

    nb_x, rc_x, rg_x, cos_x = between(rows)
    nb_s, rc_s, rg_s, cos_s = between(same)
    # случайные пары книг с тем же косинусом (по корзинам косинуса)
    rp = np.column_stack([rng.integers(0, N, 400_000), rng.integers(0, N, 400_000)])
    rcos = pair_cos(rp[:, 0], rp[:, 1])
    bins = np.quantile(cos_x, np.linspace(0, 1, 11))
    pick = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        cand = np.flatnonzero((rcos >= lo) & (rcos <= hi))
        need = int(np.sum((cos_x >= lo) & (cos_x <= hi)))
        if len(cand):
            pick += list(rng.choice(cand, min(need, len(cand)), replace=len(cand) < need))
    nb_r, _, _, cos_r = between([(-1, int(rp[i, 0]), int(rp[i, 1])) for i in pick], relevance=False)
    print(f'  пар из разных мод {len(rows):,} (косинус медиана {np.median(cos_x):.2f}); из одной моды {len(same):,} '
          f'(медиана {np.median(cos_s):.2f}); случайных с тем же косинусом {len(nb_r):,} (медиана {np.median(cos_r):.2f})')
    print(f'  книг «между» (перцентили 10/25/50/75/90): разные моды {q(nb_x)} | одна мода {q(nb_s)} | '
          f'случайные пары {q(nb_r)}')
    print(f'  доля «между» больше 50 книг: разные моды {np.mean(nb_x > 50):.0%}, одна мода {np.mean(nb_s > 50):.0%}, '
          f'случайные {np.mean(nb_r > 50):.0%}')
    print(f'  релевантность «между» (до 200 ближайших к середине): кластер из истории/ответов — разные моды '
          f'{np.mean(rc_x):.0%}, одна мода {np.mean(rc_s):.0%}; жанр из истории/ответов — разные моды {np.mean(rg_x):.0%}, '
          f'одна мода {np.mean(rg_s):.0%}')

    # --- цена усреднения
    print('\n=== 3. Цена усреднения: Recall@50 по своим ответам (оракул)')
    res = {k: [] for k in ('mean', 'two', 'each')}
    group = []
    for s in range(0, len(multi), 512):
        us = multi[s:s + 512]
        for u in us:
            a = torch.as_tensor(ans[u], device=dev)
            Ea = E[a]
            def rec(queries, per):
                sc = queries @ E.T
                top = sc.topk(per, 1).indices.flatten()
                sel = torch.unique(top)[:50] if per * len(queries) <= 50 else top
                return float(torch.isin(a, top).float().mean())
            res['mean'].append(rec(torch.nn.functional.normalize(Ea.mean(0, keepdim=True), dim=1), 50))
            c = comps[u]
            if len(c) >= 2:
                cen = torch.stack([torch.nn.functional.normalize(Ea[c[0]].mean(0), dim=0),
                                   torch.nn.functional.normalize(Ea[c[1]].mean(0), dim=0)])
            else:
                cen = torch.nn.functional.normalize(Ea.mean(0, keepdim=True), dim=1).repeat(2, 1)
            res['two'].append(rec(cen, 25))
            res['each'].append(rec(Ea, 50 // len(a)))
            group.append(len(c) >= 2)
    group = np.array(group)
    for name, gsel in (('1 мода', ~group), ('≥ 2 мод', group), ('все с ≥ 2 ответами', np.ones_like(group))):
        r = {k: np.mean(np.array(v)[gsel]) for k, v in res.items()}
        print(f'  {name:20s} ({gsel.sum():6,}): среднее ответов {r["mean"]:.3f} | центры двух мод по 25 {r["two"]:.3f} | '
              f'по {50}/|F| мест на каждый ответ {r["each"]:.3f}')


if __name__ == '__main__':
    main()
