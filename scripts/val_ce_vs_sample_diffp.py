"""
Books val: распределение, которое выучила диффузия (p̂ по M сэмплам, scripts/books_diffusion_p.py), — как оно
устроено, насколько похоже на распределение по соседям, и опыт «вектор CE против сэмпла» на нём.

1. Устройство p̂ (по каждому округлению): разных книг, доля главной, V* (масса 50 самых вероятных), энтропия,
   число интересов (кластеры k-means --interest-k) и масса 5 главных, масса в книгах истории; Recall@50 выдачи по
   частотам по собственным ответам (матожидание по порядку внутри групп равных) — это диффузия, выдающая всё
   распределение по M = 10⁴ сэмплам.
2. Сходство с распределением по соседям (scripts/val_ce_vs_sample_knn.py, --knn-k соседей, сглаживание --knn-r):
   масса p̂ на носителе p_knn, общая масса Σ min(p̂_i, p_i), косинус между распределениями по интересам.
3. Опыт «вектор CE против сэмпла» с p = p̂ (как в val_ce_vs_sample_knn.py): v_CE, точный сэмпл, центр интереса;
   ожидаемый Recall@50 по p̂ в долях от V* и Recall@50 по собственным ответам; d ∈ --dims.

    python scripts/val_ce_vs_sample_diffp.py --p checkpoints/books_temporal/cosmos_text_z_mse/diffusion_p_M10000.npz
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

from frequencies import tie_averaged_metrics                                          # noqa: E402
from val_between_purity import fit_ce                                                 # noqa: E402
from val_ce_vs_sample_knn import build_p, history_vectors, interests                  # noqa: E402

F = torch.nn.functional
K_TOP = 50


def dense_p(z, rounding: str, rows: np.ndarray, N: int, dev) -> torch.Tensor:
    """(len(rows), N) — p̂ выбранных пользователей (rows — позиции в z['users'])."""
    ptr, item, count = z[f'{rounding}_ptr'], z[f'{rounding}_item'], z[f'{rounding}_count']
    W = torch.zeros(len(rows), N, device=dev)
    for b, j in enumerate(rows):
        it = torch.as_tensor(item[ptr[j]:ptr[j + 1]].astype(np.int64), device=dev)
        c = torch.as_tensor(count[ptr[j]:ptr[j + 1]].astype(np.float32), device=dev)
        W[b, it] = c / c.sum()
    return W


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--p', type=Path, default=ROOT / 'checkpoints/books_temporal/cosmos_text_z_mse/diffusion_p_M10000.npz')
    ap.add_argument('--roundings', nargs='+', default=['l2', 'dot', 'cosine'])
    ap.add_argument('--main-rounding', default='l2', help='округление для частей 2 и 3')
    ap.add_argument('--dims', type=int, nargs='+', default=[1024, 64, 16])
    ap.add_argument('--interest-k', type=int, default=200)
    ap.add_argument('--sim-k', type=int, default=500)
    ap.add_argument('--knn-k', type=int, default=50)
    ap.add_argument('--knn-r', type=int, nargs='+', default=[1, 25])
    ap.add_argument('--samples', type=int, default=20)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--out', type=Path, default=ROOT / 'checkpoints/books_ce_vs_sample_diffp.csv')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)

    z = np.load(args.p)
    users = z['users']
    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    T = [np.asarray(t) for t in val['targets']]
    seqs = list(val['seq'])
    E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                     dtype=torch.float32, device=dev)
    N = E.shape[0]
    lab_int = torch.as_tensor(np.load(ROOT / f'checkpoints/books_kmeans_c{args.interest_k}.npy'), device=dev)
    own = [torch.as_tensor(T[u], device=dev) for u in users]
    tmax = max(len(t) for t in T)
    tgt = torch.full((len(users), tmax), -1, dtype=torch.long, device=dev)
    for b, u in enumerate(users):
        tgt[b, :len(T[u])] = torch.as_tensor(T[u], device=dev)
    print(f'{args.p.name}: пользователей {len(users)}, M = {int(z["M"]):,}')

    # --- 1. устройство p̂
    rows = []
    for r in args.roundings:
        acc = []
        for s in range(0, len(users), args.bs):
            sl = np.arange(s, min(s + args.bs, len(users)))
            W = dense_p(z, r, sl, N, dev)
            wt = torch.zeros(len(sl), args.interest_k, device=dev).index_add_(1, lab_int, W)
            hist = torch.zeros_like(W, dtype=torch.bool)
            for b, j in enumerate(sl):
                hist[b, torch.as_tensor(np.asarray(seqs[users[j]]), device=dev)] = True
            rec = tie_averaged_metrics(W, tgt[sl], (K_TOP,))[f'Recall@{K_TOP}']
            acc.append(torch.stack([(W > 0).sum(1).float(), W.max(1).values, W.topk(K_TOP, 1).values.sum(1),
                                    -(W * W.clamp(min=1e-12).log()).sum(1), (wt > 0).sum(1).float(),
                                    wt.topk(5, 1).values.sum(1), (W * hist).sum(1), rec], 1).cpu())
        a = torch.cat(acc).numpy()
        rows.append({'округление': r, 'разных книг (медиана)': np.median(a[:, 0]), 'доля главной': a[:, 1].mean(),
                     'V*': a[:, 2].mean(), 'энтропия': a[:, 3].mean(), 'интересов (медиана)': np.median(a[:, 4]),
                     'масса 5 интересов': a[:, 5].mean(), 'в истории': a[:, 6].mean(),
                     'Recall@50 по частотам (свои)': np.nanmean(a[:, 7])})
    print('\n=== 1. Устройство p̂')
    print(pd.DataFrame(rows).set_index('округление').round(4).to_string())

    # --- 2. сходство с распределением по соседям
    lab_sim = np.load(ROOT / f'checkpoints/books_kmeans_c{args.sim_k}.npy')
    Hv = torch.as_tensor(history_vectors(seqs, lab_sim, args.sim_k), device=dev)
    ut = torch.as_tensor(users, device=dev)
    sim = Hv[ut] @ Hv.T
    sim[torch.arange(len(users), device=dev), ut] = -2
    knn = sim.topk(args.knn_k, 1).indices.cpu().numpy()
    Xfull = F.normalize(E - E.mean(0), dim=1)
    need = np.unique(np.concatenate([T[n] for n in knn.ravel()]))
    pos = {int(x): i for i, x in enumerate(need)}
    nt = torch.as_tensor(need, device=dev)
    nbr = torch.cat([(Xfull[nt[s:s + 1024]] @ Xfull.T).topk(max(args.knn_r), 1).indices for s in range(0, len(need), 1024)])
    rows = []
    for rr in args.knn_r:
        acc = []
        for s in range(0, len(users), args.bs):
            sl = np.arange(s, min(s + args.bs, len(users)))
            Wd = dense_p(z, args.main_rounding, sl, N, dev)
            Wk = build_p(knn[sl], T, nbr, pos, rr, N, dev)
            id_ = torch.zeros(len(sl), args.interest_k, device=dev).index_add_(1, lab_int, Wd)
            ik = torch.zeros(len(sl), args.interest_k, device=dev).index_add_(1, lab_int, Wk)
            acc.append(torch.stack([(Wd * (Wk > 0)).sum(1), torch.minimum(Wd, Wk).sum(1),
                                    F.cosine_similarity(id_, ik, dim=1)], 1).cpu())
        a = torch.cat(acc).numpy()
        rows.append({'соседи': f'k={args.knn_k}, r={rr}', 'масса p̂ на носителе p_knn': a[:, 0].mean(),
                     'общая масса Σ min': a[:, 1].mean(), 'косинус по интересам': a[:, 2].mean()})
    print(f'\n=== 2. Сходство p̂ ({args.main_rounding}) с распределением по соседям')
    print(pd.DataFrame(rows).set_index('соседи').round(3).to_string())

    # --- 3. вектор CE против сэмпла на p̂
    X0 = F.normalize(E, dim=1)
    X0 = X0 - X0.mean(0)
    _, _, Vh = torch.linalg.svd(X0, full_matrices=False)
    res = []
    for d in args.dims:
        X = F.normalize(X0 @ Vh[:d].T, dim=1)
        for s in range(0, len(users), args.bs):
            sl = np.arange(s, min(s + args.bs, len(users)))
            B = len(sl)
            W = dense_p(z, args.main_rounding, sl, N, dev)
            vstar = W.topk(K_TOP, 1).values.sum(1)
            hit_own = lambda top: torch.stack([torch.isin(own[sl[b]], top[b]).float().mean() for b in range(B)])
            v = fit_ce(X, W, F.normalize(W @ X, dim=1), None, args.steps, args.lr)
            top = (v @ X.T).topk(K_TOP, 1).indices
            r_ce, o_ce = W.gather(1, top).sum(1), hit_own(top)
            smp = torch.multinomial(W, args.samples, replacement=True)
            r_s = torch.zeros(B, device=dev)
            o_s = torch.zeros(B, device=dev)
            for j in range(args.samples):
                ts = (X[smp[:, j]] @ X.T).topk(K_TOP, 1).indices
                r_s += W.gather(1, ts).sum(1) / args.samples
                o_s += hit_own(ts) / args.samples
            wt, cen = interests(W, X, lab_int, args.interest_k)
            r_c = torch.zeros(B, device=dev)
            o_c = torch.zeros(B, device=dev)
            for b in range(B):
                ids = wt[b].nonzero().squeeze(1)
                tc = (cen[b, ids] @ X.T).topk(K_TOP, 1).indices
                pw = wt[b, ids]
                r_c[b] = (W[b][tc].sum(1) * pw).sum()
                o_c[b] = ((tc[:, :, None] == own[sl[b]][None, None, :]).any(1).float().mean(1) * pw).sum()
            for b in range(B):
                res.append({'d': d, 'польз.': int(users[sl[b]]), 'V*': vstar[b].item(), 'CE': r_ce[b].item(),
                            'сэмпл': r_s[b].item(), 'центр': r_c[b].item(), 'свои: CE': o_ce[b].item(),
                            'свои: сэмпл': o_s[b].item(), 'свои: центр': o_c[b].item()})
        print(f'  d={d} готово', flush=True)
    df = pd.DataFrame(res)
    df.to_csv(args.out, index=False)
    g = df.assign(**{'CE / V*': df['CE'] / df['V*'] * 100, 'сэмпл / V*': df['сэмпл'] / df['V*'] * 100,
                     'центр / V*': df['центр'] / df['V*'] * 100, 'центр лучше': (df['центр'] > df['CE']) * 100,
                     'сэмпл лучше': (df['сэмпл'] > df['CE']) * 100}).groupby('d', sort=False)
    out = g[['CE / V*', 'сэмпл / V*', 'центр / V*', 'центр лучше', 'сэмпл лучше']].mean()
    out.insert(0, 'V*', g['V*'].mean() * 100)
    for c in ('свои: CE', 'свои: сэмпл', 'свои: центр'):
        out[c] = g[c].mean() * 100
    print(f'\n=== 3. Вектор CE против сэмпла на p̂ ({args.main_rounding}); Recall — % (по p̂ — доля от V*, свои — по ответам)')
    print(out.round(1).to_string())


if __name__ == '__main__':
    main()
