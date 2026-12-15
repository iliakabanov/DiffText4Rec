"""
Books val: тот же опыт, что scripts/val_ce_vs_sample.py (вектор CE против сэмпла из распределения следующего товара),
но с другой предпосылкой о распределении: p(· | h) — таргеты k соседей пользователя по истории, сглаженные.

Распределение пользователя u:
  N(u) — k ближайших к u пользователей val по истории (мешок кластеров k-means k = --sim-k, веса TF-IDF, косинус;
  сам u исключён); у соседа n ответы T(n) (до 5 книг после отсечки);
  p(i | h_u) = (1/k) Σ_{n ∈ N(u)} (1/|T(n)|) Σ_{t ∈ T(n)} (1/r) · [i ∈ N_r(t)],
  N_r(t) — r ближайших к t книг по косинусу в полном пространстве Qwen (r = 1 — сама книга): сглаживание, чтобы
  почти-копии прочитанных соседями книг не считались нерелевантными.
Интересы — кластеры k-means (k = --interest-k) книг распределения; вес интереса — суммарная вероятность его книг,
центр — нормированное p-взвешенное среднее его книг в S_d.

Выдача — top-50 по косинусу в S_d (Qwen → нормировка → центрирование → первые d главных компонент → нормировка).
Способы получить один v (как в val_ce_vs_sample.py):
  v_CE           — argmax Σ p_i log softmax⟨v, e_i⟩ (норма свободна);
  точный сэмпл   — v = e_i, i ~ p (среднее по --samples сэмплам);
  центр интереса — интерес ~ его вес, v — его центр (ожидание точно, по всем интересам).
Метрики: ожидаемый Recall@50 по p в долях от V* (сумма 50 наибольших p_i); Recall@50 по собственным ответам
пользователя (проверка, насколько построенное p похоже на правду); доля пользователей, у которых центр лучше v_CE.
Где лежат потери v_CE: вытеснители — нерелевантные (p = 0) книги среди первых min(50, |supp p|) мест; «из середины» —
из центров и середин пар 5 самых тяжёлых интересов ближе всего середина; калибровка — свои книги из тех же мест
выдачи и случайные книги каталога.

Группы: «соседи» (основная) и «случайные соседи» (k случайных пользователей val вместо ближайших — интересы,
не связанные с историей и между собой).

    python scripts/val_ce_vs_sample_knn.py [--dims 1024 64 16] [--ks 10 50 200] [--rs 1 5 25 50] [--users 1000]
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
TOP_INTERESTS = 5


def history_vectors(seqs: list, lab: np.ndarray, k: int) -> np.ndarray:
    """Мешок кластеров истории с весами TF-IDF, L2-нормировка."""
    C = np.zeros((len(seqs), k), dtype=np.float32)
    for u, s in enumerate(seqs):
        np.add.at(C[u], lab[np.asarray(s)], 1.0)
    idf = np.log(len(seqs) / (1.0 + (C > 0).sum(0)))
    V = C * idf
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)


def build_p(neigh: np.ndarray, T: list, nbr: torch.Tensor, pos: dict, r: int, N: int, dev) -> torch.Tensor:
    """(B, N): смесь сглаженных таргетов соседей, каждый сосед с весом 1/k."""
    W = torch.zeros(len(neigh), N, device=dev)
    for b, nb in enumerate(neigh):
        idx, wts = [], []
        for n in nb:
            t = T[n]
            if len(t) == 0:                                  # у соседа нет ответов (тёплый каталог) — масса < 1
                continue
            rows = nbr[[pos[int(x)] for x in t], :r].reshape(-1)
            idx.append(rows)
            wts.append(torch.full((len(rows),), 1.0 / (len(nb) * len(t) * r), device=dev))
        W[b].index_add_(0, torch.cat(idx), torch.cat(wts))
    return W


def interests(W: torch.Tensor, X: torch.Tensor, labt: torch.Tensor, k_int: int):
    """По строкам W: веса интересов (B, k_int) и центры (B, k_int, d) — p-взвешенное среднее книг кластера в S_d."""
    B = W.shape[0]
    wt = torch.zeros(B, k_int, device=W.device).index_add_(1, labt, W)
    cen = torch.zeros(B, k_int, X.shape[1], device=W.device)
    for b in range(B):
        nz = W[b].nonzero().squeeze(1)
        cen[b].index_add_(0, labt[nz], W[b, nz, None] * X[nz])
    return wt, F.normalize(cen, dim=2)


def middle_share(e: torch.Tensor, cen: torch.Tensor, cv: torch.Tensor, mask: torch.Tensor) -> tuple:
    """e (B, L, d) — книги, cen (B, M, d) — центры интересов, cv (B, M) — валидность; книга «из середины», если из
    центров и середин пар ближе всего середина. → (число «из середины», число книг) по строкам среди mask."""
    pairs = list(itertools.combinations(range(cen.shape[1]), 2))
    pj = torch.as_tensor([p[0] for p in pairs], device=e.device)
    pl = torch.as_tensor([p[1] for p in pairs], device=e.device)
    mid = F.normalize(cen[:, pj] + cen[:, pl], dim=2)
    mv = cv[:, pj] & cv[:, pl]
    sc = torch.einsum('bld,bjd->blj', e, cen).masked_fill(~cv[:, None, :], float('-inf')).max(2).values
    sm = torch.einsum('bld,bjd->blj', e, mid).masked_fill(~mv[:, None, :], float('-inf')).max(2).values
    hit = (sm > sc) & mask
    return hit.sum(1).float(), mask.sum(1).float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dims', type=int, nargs='+', default=[1024, 64, 16])
    ap.add_argument('--ks', type=int, nargs='+', default=[10, 50, 200], help='число соседей')
    ap.add_argument('--rs', type=int, nargs='+', default=[1, 5, 25, 50], help='сглаживание: r ближайших книг к таргету')
    ap.add_argument('--users', type=int, default=1000)
    ap.add_argument('--sim-k', type=int, default=500, help='кластеры k-means для похожести историй')
    ap.add_argument('--interest-k', type=int, default=200, help='кластеры k-means для интересов')
    ap.add_argument('--samples', type=int, default=20)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(ROOT / 'checkpoints/books_ce_vs_sample_knn.csv'))
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    seqs = list(val['seq'])
    T = [np.asarray(t) for t in val['targets']]
    U = len(T)
    lab_sim = np.load(ROOT / f'checkpoints/books_kmeans_c{args.sim_k}.npy')
    lab_int = torch.as_tensor(np.load(ROOT / f'checkpoints/books_kmeans_c{args.interest_k}.npy'), device=dev)

    users = rng.choice(U, min(args.users, U), replace=False)
    Hv = torch.as_tensor(history_vectors(seqs, lab_sim, args.sim_k), device=dev)
    sim = Hv[torch.as_tensor(users, device=dev)] @ Hv.T
    sim[torch.arange(len(users), device=dev), torch.as_tensor(users, device=dev)] = -2       # без самого себя
    kmax = max(args.ks)
    knn = sim.topk(kmax, 1).indices.cpu().numpy()                                              # по убыванию похожести
    rnd = np.stack([rng.choice(U - 1, kmax, replace=False) for _ in users])               # без повторов
    rnd = rnd + (rnd >= users[:, None])                                                    # и без самого себя
    groups = {'соседи': knn, 'случайные соседи': rnd}

    E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                     dtype=torch.float32, device=dev)
    N = E.shape[0]
    Xfull = F.normalize(E - E.mean(0), dim=1)
    X0 = F.normalize(E, dim=1)
    X0 = X0 - X0.mean(0)
    _, _, Vh = torch.linalg.svd(X0, full_matrices=False)

    need = np.unique(np.concatenate([np.concatenate([T[n] for n in g.ravel()]) for g in groups.values()]))
    pos = {int(x): i for i, x in enumerate(need)}
    nt = torch.as_tensor(need, device=dev)
    rmax = max(args.rs)
    nbr = torch.cat([(Xfull[nt[s:s + 1024]] @ Xfull.T).topk(rmax, 1).indices for s in range(0, len(need), 1024)])
    rand_items = torch.randperm(N, device=dev)[:200]
    own_T = [torch.as_tensor(T[u], device=dev) for u in users]

    rows = []
    for d in args.dims:
        X = F.normalize(X0 @ Vh[:d].T, dim=1)
        for k in args.ks:
            for r in args.rs:
                t0 = time.time()
                for g, neigh_all in groups.items():
                    for s in range(0, len(users), args.bs):
                        ub = np.arange(s, min(s + args.bs, len(users)))
                        B = len(ub)
                        W = build_p(neigh_all[ub, :k], T, nbr, pos, r, N, dev)
                        vstar = W.topk(K_TOP, 1).values.sum(1)
                        own_hit = lambda top: torch.stack([torch.isin(own_T[ub[b]], top[b]).float().mean() for b in range(B)])
                        # v_CE
                        v = fit_ce(X, W, F.normalize(W @ X, dim=1), None, args.steps, args.lr)
                        top = (v @ X.T).topk(K_TOP, 1).indices
                        r_ce, o_ce = W.gather(1, top).sum(1), own_hit(top)
                        # точный сэмпл
                        smp = torch.multinomial(W, args.samples, replacement=True)
                        r_s = torch.zeros(B, device=dev)
                        o_s = torch.zeros(B, device=dev)
                        for j in range(args.samples):
                            ts = (X[smp[:, j]] @ X.T).topk(K_TOP, 1).indices
                            r_s += W.gather(1, ts).sum(1) / args.samples
                            o_s += own_hit(ts) / args.samples
                        # центр интереса (ожидание по весам интересов)
                        wt, cen = interests(W, X, lab_int, args.interest_k)
                        r_c = torch.zeros(B, device=dev)
                        o_c = torch.zeros(B, device=dev)
                        n_int = (wt > 0).sum(1)
                        for b in range(B):
                            ids = wt[b].nonzero().squeeze(1)
                            tc = (cen[b, ids] @ X.T).topk(K_TOP, 1).indices               # (m, 50)
                            pw = wt[b, ids]
                            r_c[b] = (W[b][tc].sum(1) * pw).sum()
                            hit = (tc[:, :, None] == own_T[ub[b]][None, None, :]).any(1)  # (m, |F|)
                            o_c[b] = (hit.float().mean(1) * pw).sum()
                        # где лежат вытеснители v_CE: 5 самых тяжёлых интересов
                        L = (W > 0).sum(1).clamp(max=K_TOP)
                        inL = torch.arange(K_TOP, device=dev)[None, :] < L[:, None]
                        rel = W.gather(1, top) > 0
                        tw, ti = wt.topk(TOP_INTERESTS, 1)
                        c5 = cen.gather(1, ti[..., None].expand(-1, -1, X.shape[1]))
                        cv = tw > 0
                        e = X[top]
                        nb_, ni_ = middle_share(e, c5, cv, ~rel & inL)
                        ob_, on_ = middle_share(e, c5, cv, rel & inL)
                        rb_, rn_ = middle_share(X[rand_items].expand(B, -1, -1), c5, cv,
                                                torch.ones(B, len(rand_items), dtype=torch.bool, device=dev))
                        top5_mass = tw.sum(1)
                        for b in range(B):
                            rows.append({'d': d, 'k': k, 'r': r, 'группа': g, 'польз.': int(users[ub[b]]),
                                         '|supp p|': int((W[b] > 0).sum()), 'интересов': int(n_int[b]),
                                         'масса 5 интересов': top5_mass[b].item(), 'V*': vstar[b].item(),
                                         'CE': r_ce[b].item(), 'сэмпл': r_s[b].item(), 'центр интереса': r_c[b].item(),
                                         'свои ответы: CE': o_ce[b].item(), 'свои ответы: сэмпл': o_s[b].item(),
                                         'свои ответы: центр': o_c[b].item(),
                                         'вытеснителей': (~rel[b] & inL[b]).sum().item() / L[b].item(),
                                         'вытесн. из середины': nb_[b].item(), 'вытесн.': ni_[b].item(),
                                         'свои из середины': ob_[b].item(), 'своих': on_[b].item(),
                                         'случайные из середины': (rb_[b] / rn_[b]).item()})
                cur = pd.DataFrame(rows)
                cur = cur[(cur.d == d) & (cur.k == k) & (cur.r == r)]
                for g, x in cur.groupby('группа', sort=False):
                    print(f'd={d} k={k} r={r} {g}: V* {x["V*"].mean():.1%}; CE {np.mean(x["CE"] / x["V*"]):.0%}, '
                          f'сэмпл {np.mean(x["сэмпл"] / x["V*"]):.0%}, центр {np.mean(x["центр интереса"] / x["V*"]):.0%} '
                          f'(от V*); центр лучше у {np.mean(x["центр интереса"] > x["CE"]):.0%}; свои ответы: CE '
                          f'{x["свои ответы: CE"].mean():.1%}, сэмпл {x["свои ответы: сэмпл"].mean():.1%}, центр '
                          f'{x["свои ответы: центр"].mean():.1%}; вытесн. {x["вытеснителей"].mean():.0%}, из середины '
                          f'{x["вытесн. из середины"].sum() / max(x["вытесн."].sum(), 1):.0%} (свои '
                          f'{x["свои из середины"].sum() / max(x["своих"].sum(), 1):.0%}, случайные '
                          f'{x["случайные из середины"].mean():.0%})   [{time.time() - t0:.0f} с]', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    df['CE / V*'] = df['CE'] / df['V*'] * 100
    df['сэмпл / V*'] = df['сэмпл'] / df['V*'] * 100
    df['центр / V*'] = df['центр интереса'] / df['V*'] * 100
    df['центр лучше'] = (df['центр интереса'] > df['CE']) * 100
    g = df.groupby(['группа', 'd', 'k', 'r'], sort=False)
    out = g[['V*', 'CE / V*', 'сэмпл / V*', 'центр / V*', 'центр лучше']].mean()
    out['V*'] *= 100
    for c in ('свои ответы: CE', 'свои ответы: сэмпл', 'свои ответы: центр', 'вытеснителей'):
        out[c] = g[c].mean() * 100
    out['из середины'] = g['вытесн. из середины'].sum() / g['вытесн.'].sum().clip(lower=1) * 100
    out['свои из середины'] = g['свои из середины'].sum() / g['своих'].sum().clip(lower=1) * 100
    out['случайные из середины'] = g['случайные из середины'].mean() * 100
    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 30)
    print(out.round(1).to_string())


if __name__ == '__main__':
    main()
