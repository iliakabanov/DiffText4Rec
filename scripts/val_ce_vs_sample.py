"""
Books val: один вектор v двумя способами — минимизатор ожидаемой CE (SASRec) и один сэмпл из распределения
следующего товара (идеальная диффузия). Кто даёт больший ожидаемый Recall@50 и откуда потери.

Распределение следующего товара задаётся смесью равномерных окрестностей: для пользователя с ответами F
  w_i = (1/|F|) · Σ_{t ∈ F} (1/r) · [i ∈ N_r(t)],
N_r(t) — r ближайших к t книг по косинусу в полном пространстве Qwen (центрированном). r перебирается.
Выдача — top-50 по косинусу в S_d: Qwen → нормировка → центрирование → первые d главных компонент → нормировка.

Для каждого пользователя, d и r:
  V*        — лучший возможный ожидаемый Recall@50 = сумма 50 наибольших w_i;
  CE        — R(v_CE), v_CE = argmax Σ w_i log softmax⟨v, e_i⟩ (норма свободна, Adam);
  сэмпл     — E R(e_i), i ~ w (среднее по --samples сэмплам);
  центр интереса — E R(c_t), t ~ равномерно по F, c_t — норм. среднее N_r(t) в S_d (сэмплер, который выдаёт центр
              моды, а не случайный её товар; на синтетике так вела себя неидеальная диффузия);
  R(v) = Σ_{i ∈ top-50(v)} w_i; в сводке — R / V*.
Откуда потери CE (пользователи с ≥ 2 ответами): доля вытеснителей — нерелевантных (w = 0) книг в первых
min(50, |supp w|) местах выдачи v_CE (при идеальной выдаче там только нужные книги) — и среди них доля
«из середины» — книга ближе к середине какой-либо пары интересов, чем к центрам всех интересов (центр интереса —
норм. среднее его окрестности в S_d, середина пары — норм(c_j + c_l)). Калибровка: та же доля у нужных книг в тех же
местах выдачи v_CE («свои» — запрос сам у середины, поэтому всё, что он достаёт, к ней тяготеет) и у случайных книг.

Группы: |F| ≥ 2 (основная); случайные сочетания (ответы основной группы заменены ответами |F| разных случайных
пользователей); |F| = 1 (контроль: один интерес, середины нет).

    python scripts/val_ce_vs_sample.py [--dims 1024 64 16] [--rs 5 25 100 500] [--users 1000]
"""
from __future__ import annotations

import argparse
import itertools
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from val_between_purity import fit_ce

ROOT = Path(__file__).resolve().parent.parent
F = torch.nn.functional
K_TOP = 50


def build_w(nbr: torch.Tensor, pos: dict, users: list, r: int, N: int) -> torch.Tensor:
    """(B, N): смесь равномерных окрестностей ответов."""
    W = torch.zeros(len(users), N, device=nbr.device)
    for b, t in enumerate(users):
        idx = nbr[[pos[x] for x in t], :r].reshape(-1)
        W[b].index_add_(0, idx, torch.full((len(idx),), 1.0 / (len(t) * r), device=nbr.device))
    return W


def between_share(X: torch.Tensor, nbr: torch.Tensor, pos: dict, users: list, r: int,
                  items: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Для книг items (B, L) с маской mask: сколько из них ближе к середине пары интересов, чем к центрам всех
    интересов. → (число «из середины», число книг) по строкам."""
    B = len(users)
    fmax = max(len(t) for t in users)
    cen = torch.zeros(B, fmax, X.shape[1], device=X.device)
    cv = torch.zeros(B, fmax, dtype=torch.bool, device=X.device)
    for b, t in enumerate(users):
        cen[b, :len(t)] = F.normalize(X[nbr[[pos[x] for x in t], :r]].mean(1), dim=1)
        cv[b, :len(t)] = True
    pairs = list(itertools.combinations(range(fmax), 2))
    pj = torch.as_tensor([p[0] for p in pairs], device=X.device)
    pl = torch.as_tensor([p[1] for p in pairs], device=X.device)
    mid = F.normalize(cen[:, pj] + cen[:, pl], dim=2)
    mv = cv[:, pj] & cv[:, pl]
    e = X[items]                                                                   # (B, L, d)
    sc = torch.einsum('bld,bjd->blj', e, cen).masked_fill(~cv[:, None, :], float('-inf')).max(2).values
    sm = torch.einsum('bld,bjd->blj', e, mid).masked_fill(~mv[:, None, :], float('-inf')).max(2).values
    hit = (sm > sc) & mask
    return hit.sum(1).float(), mask.sum(1).float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dims', type=int, nargs='+', default=[1024, 64, 16])
    ap.add_argument('--rs', type=int, nargs='+', default=[5, 25, 100, 500])
    ap.add_argument('--users', type=int, default=1000, help='пользователей с |F| ≥ 2; с |F| = 1 — половина')
    ap.add_argument('--samples', type=int, default=20)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(ROOT / 'checkpoints/books_ce_vs_sample.csv'))
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    T = [np.asarray(t) for t in val['targets']]
    multi = [T[i] for i in np.flatnonzero([len(t) >= 2 for t in T])]
    single = [T[i] for i in np.flatnonzero([len(t) == 1 for t in T])]
    main_users = [multi[i] for i in rng.choice(len(multi), min(args.users, len(multi)), replace=False)]
    # случайные сочетания: у каждого пользователя основной группы ответы заменены случайными ответами
    # |F| разных случайных пользователей val (по одному от каждого) — интересы, не связанные между собой
    rnd = [np.array([T[u][rng.integers(len(T[u]))] for u in rng.choice(len(T), len(t), replace=False)])
           for t in main_users]
    groups = {'|F| ≥ 2': main_users,
              'случайные сочетания': rnd,
              '|F| = 1 (контроль)': [single[i] for i in rng.choice(len(single), min(args.users // 2, len(single)), replace=False)]}

    E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                     dtype=torch.float32, device=dev)
    N = E.shape[0]
    Xfull = F.normalize(E - E.mean(0), dim=1)
    X0 = F.normalize(E, dim=1)
    X0 = X0 - X0.mean(0)
    _, _, Vh = torch.linalg.svd(X0, full_matrices=False)

    tid = np.unique(np.concatenate([np.concatenate(g) for g in groups.values()]))
    pos = {int(x): i for i, x in enumerate(tid)}
    tt = torch.as_tensor(tid, device=dev)
    rmax = max(args.rs)
    nbr = torch.cat([(Xfull[tt[s:s + 1024]] @ Xfull.T).topk(rmax, 1).indices for s in range(0, len(tid), 1024)])
    rand_items = torch.randperm(N, device=dev)[:200]

    rows = []
    for d in args.dims:
        X = F.normalize(X0 @ Vh[:d].T, dim=1)
        for r in args.rs:
            t0 = time.time()
            for g, users in groups.items():
                for s in range(0, len(users), args.bs):
                    ub = users[s:s + args.bs]
                    B = len(ub)
                    W = build_w(nbr, pos, ub, r, N)
                    vstar = W.topk(K_TOP, 1).values.sum(1)
                    v = fit_ce(X, W, F.normalize(W @ X, dim=1), None, args.steps, args.lr)
                    top = (v @ X.T).topk(K_TOP, 1).indices
                    r_ce = W.gather(1, top).sum(1)
                    smp = torch.multinomial(W, args.samples, replacement=True)    # (B, S)
                    r_s = torch.zeros(B, device=dev)
                    for j in range(args.samples):
                        ts = (X[smp[:, j]] @ X.T).topk(K_TOP, 1).indices
                        r_s += W.gather(1, ts).sum(1) / args.samples
                    # вытеснители: нерелевантные книги в первых min(50, |supp w|) местах — при идеальной выдаче там
                    # стояли бы только нужные; хвост top-50 после всех нужных книг неизбежно нерелевантен
                    L = (W > 0).sum(1).clamp(max=K_TOP)
                    irr = (W.gather(1, top) == 0) & (torch.arange(K_TOP, device=dev)[None, :] < L[:, None])
                    # сэмпл центра интереса: интерес (ответ t) с вероятностью 1/|F|, запрос — норм. среднее его
                    # окрестности в S_d; ожидание считается точно (усреднение по всем ответам)
                    r_c = torch.zeros(B, device=dev)
                    for b, t in enumerate(ub):
                        cen = F.normalize(X[nbr[[pos[x] for x in t], :r]].mean(1), dim=1)
                        tc = (cen @ X.T).topk(K_TOP, 1).indices
                        r_c[b] = W[b][tc].sum(1).mean()
                    if 'контроль' not in g:
                        nb, ni = between_share(X, nbr, pos, ub, r, top, irr)
                        # контроль «свои»: нужные книги в тех же первых местах выдачи v_CE — если и они «из середины»
                        # так же часто, то это следствие положения запроса, а не особенность вытеснителей
                        own = (W.gather(1, top) > 0) & (torch.arange(K_TOP, device=dev)[None, :] < L[:, None])
                        ob, on = between_share(X, nbr, pos, ub, r, top, own)
                        rb, rn = between_share(X, nbr, pos, ub, r, rand_items.expand(B, -1),
                                               torch.ones(B, len(rand_items), dtype=torch.bool, device=dev))
                    else:
                        nb = ni = ob = on = rb = rn = torch.full((B,), float('nan'), device=dev)
                    for b in range(B):
                        rows.append({'d': d, 'r': r, 'группа': g, '|F|': len(ub[b]), 'V*': vstar[b].item(),
                                     'CE': r_ce[b].item(), 'сэмпл': r_s[b].item(), 'центр интереса': r_c[b].item(),
                                     'нерелевантных в top-50 CE': (irr[b].sum() / L[b]).item(),
                                     'из середины': nb[b].item(), 'нерелевантных': ni[b].item(),
                                     'свои из середины': ob[b].item(), 'своих': on[b].item(),
                                     'случайные из середины': (rb[b] / rn[b]).item()})
            df = pd.DataFrame(rows)
            cur = df[(df.d == d) & (df.r == r)]
            for g, x in cur.groupby('группа', sort=False):
                print(f'd={d} r={r} {g}: CE {np.mean(x["CE"] / x["V*"]):.1%}, сэмпл {np.mean(x["сэмпл"] / x["V*"]):.1%} '
                      f'(от V*); сэмпл лучше у {np.mean(x["сэмпл"] > x["CE"]):.0%} польз.; нерелевантных в CE '
                      f'{x["нерелевантных в top-50 CE"].mean():.0%}, из них из середины '
                      f'{x["из середины"].sum() / max(x["нерелевантных"].sum(), 1):.0%} (свои '
                      f'{x["свои из середины"].sum() / max(x["своих"].sum(), 1):.0%}, случайные {x["случайные из середины"].mean():.0%})'
                      f'   [{time.time() - t0:.0f} с]', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    df['CE / V*'] = df['CE'] / df['V*'] * 100
    df['сэмпл / V*'] = df['сэмпл'] / df['V*'] * 100
    df['центр / V*'] = df['центр интереса'] / df['V*'] * 100
    df['сэмпл лучше'] = (df['сэмпл'] > df['CE']) * 100
    df['центр лучше'] = (df['центр интереса'] > df['CE']) * 100
    g = df.groupby(['группа', 'd', 'r'], sort=False)
    out = g[['CE / V*', 'сэмпл / V*', 'центр / V*', 'сэмпл лучше', 'центр лучше']].mean()
    out['нерелев. в CE, %'] = g['нерелевантных в top-50 CE'].mean() * 100
    out['из середины, %'] = g['из середины'].sum() / g['нерелевантных'].sum().clip(lower=1) * 100
    out['свои из середины, %'] = g['свои из середины'].sum() / g['своих'].sum().clip(lower=1) * 100
    out['случайные из середины, %'] = g['случайные из середины'].mean() * 100
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    print(out.round(1).to_string())


if __name__ == '__main__':
    main()
