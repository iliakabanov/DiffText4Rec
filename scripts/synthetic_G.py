"""
Потеря одновекторной выдачи от выразительности на синтетике: G(h) = V*(h) − V_lin(h).

w_i(h) = P(i ∈ F_u | h) / |F_u| (|F_u| = n_answers = 5) — по параметрам генератора (scripts/make_synthetic.py):
мода выбирается независимо на каждом ответе (число ответов в моде m ~ Binom(5, π_m)), товар моды — без возвращения
∝ exp(cos(e, p_m)/κ) среди непросмотренных. Вероятности включения для κ < ∞ — Монте-Карло (Гумбель-top-n), две
независимые половины сэмплов: по первой выбираются наборы (S*, оптимизация v), по второй считается их значение —
без смещения отбора. Для κ = ∞ — точно: P(i ∈ F_u) = 5 π_m / |непросмотренные моды m|.

V*(h)   = сумма K наибольших w_i среди непросмотренных (выдача без истории, как eval.exclude_seen в configs/synthetic).
V_lin(h) = max_v Σ_{i ∈ top-K ⟨v, e⟩} w_i — нижняя оценка: лучший из стартов (личные точки мод, их взвешенная
середина), взвешенной CE по w и гладкого top-K (сигмоида вокруг порога между K-м и K+1-м скором) из нескольких
стартов. Поэтому G в таблице — оценка сверху; «G = 0» — найден v, ставящий набор с суммой V* наверх.
Плюс фактический Recall@50 по настоящим F_u: выдача оракула (top-K по w) и лучшего найденного v.

    python scripts/synthetic_G.py data/processed/synthetic_between data/processed/synthetic_random \
        data/processed/synthetic_between_uniform data/processed/synthetic_random_uniform
"""
from __future__ import annotations

import argparse
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from make_synthetic import log_mode_weights   # noqa: E402
from synthetic_checks import load             # noqa: E402

K = 50


def inclusion_weights(ds: dict, sims: int, dev: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Две независимые оценки w (U, N) — для отбора и для оценки; при κ = ∞ обе точные и равны."""
    users, val, emb = ds['users'], ds['val'], ds['emb']
    kappa, n_ans = ds['params']['kappa'], ds['params']['n_answers']
    item_cluster = ds['items']['cluster'].to_numpy()
    members = {c: np.flatnonzero(item_cluster == c) for c in np.unique(item_cluster)}
    U, N = len(users), len(emb)
    rows_u, rows_pi, rows_idx, rows_logw = [], [], [], []
    width = max(len(m) for m in members.values())
    for u, (clusters, weights, points, hist) in enumerate(zip(users['clusters'], users['weights'], users['points'],
                                                              val['seq'])):
        seen = set(hist)
        for c, pi, p in zip(clusters, weights, points):
            idx = np.array([i for i in members[c] if i not in seen])
            logw = np.full(width, -np.inf)
            logw[:len(idx)] = log_mode_weights(ds['params'], ds['items'], emb, idx, np.asarray(p))
            pad = np.full(width, -1)
            pad[:len(idx)] = idx
            rows_u.append(u), rows_pi.append(pi), rows_idx.append(pad), rows_logw.append(logw)
    r_u = torch.tensor(rows_u, device=dev)
    r_pi = torch.tensor(rows_pi, device=dev, dtype=torch.float64)
    r_idx = torch.tensor(np.stack(rows_idx), device=dev)
    r_logw = torch.tensor(np.stack(rows_logw), device=dev, dtype=torch.float32)
    binom = torch.stack([comb(n_ans, n) * r_pi ** n * (1 - r_pi) ** (n_ans - n) for n in range(n_ans + 1)], 1)  # (R, 6)

    outs = []
    for half in range(2):
        if np.isinf(kappa):
            cnt = (r_idx >= 0).sum(1, keepdim=True).double()
            p_incl = (n_ans * r_pi[:, None] / cnt) * (r_idx >= 0)
        else:
            g = torch.Generator(device=dev).manual_seed(seed + half)
            p_incl = torch.zeros(len(r_idx), width, device=dev, dtype=torch.float64)
            for s in range(0, len(r_idx), 200):
                lw = r_logw[s:s + 200]
                keys = lw[:, None, :] - torch.log(-torch.log(torch.rand(lw.shape[0], sims, width, device=dev,
                                                                         generator=g).clamp(min=1e-20)))
                top = keys.topk(n_ans, -1).indices                                       # (r, sims, 5)
                for n in range(1, n_ans + 1):
                    hit = torch.zeros(lw.shape[0], width, device=dev, dtype=torch.float64)
                    hit.scatter_add_(1, top[..., :n].reshape(lw.shape[0], -1),
                                     torch.ones(lw.shape[0], sims * n, device=dev, dtype=torch.float64))
                    p_incl[s:s + 200] += binom[s:s + 200, n, None] * hit / sims
        W = torch.zeros(U, N, device=dev, dtype=torch.float64)
        valid = r_idx >= 0
        W.index_put_((r_u[:, None].expand_as(r_idx)[valid], r_idx[valid]), (p_incl / n_ans)[valid], accumulate=True)
        outs.append(W.float())
    return outs[0], outs[1]


def best_linear(E, Wsel, Wev, hist_mask, inits, steps: int):
    """Лучший найденный v на пользователя по значению на Wsel; возвращает (v, V по Wev)."""
    def topk_idx(v):
        s = (v @ E.T).masked_fill(hist_mask, -torch.inf)
        return s.topk(K, 1).indices

    best_v = inits[0].clone()
    best_val = Wsel.gather(1, topk_idx(best_v)).sum(1)

    def consider(v):
        nonlocal best_v, best_val
        val = Wsel.gather(1, topk_idx(v)).sum(1)
        better = val > best_val
        best_v[better], best_val[better] = v[better], val[better]

    for v in inits[1:]:
        consider(v)
    wn = Wsel / Wsel.sum(1, keepdim=True)
    # взвешенная CE: популяционный оптимум softmax-модели при данном h
    for v0 in inits:
        v = (v0 * 5).clone().requires_grad_(True)
        opt = torch.optim.Adam([v], lr=0.1)
        for it in range(steps):
            s = (v @ E.T).masked_fill(hist_mask, -torch.inf)
            loss = -(wn * torch.log_softmax(s, 1).masked_fill(hist_mask, 0)).sum(1).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % 20 == 19:
                consider(v.detach())
    # гладкий top-K: Σ w · σ((s − порог)/τ), v на единичной сфере, τ отжигается
    for v0 in [best_v.clone(), *inits]:
        v = v0.clone().requires_grad_(True)
        opt = torch.optim.Adam([v], lr=0.02)
        for it in range(steps):
            tau = 0.05 * (0.02 ** (it / steps))
            vn = torch.nn.functional.normalize(v, dim=1)
            s = (vn @ E.T).masked_fill(hist_mask, -1e4)
            kk = s.topk(K + 1, 1).values.detach()
            thr = (kk[:, K - 1] + kk[:, K]) / 2
            obj = (Wsel * torch.sigmoid((s - thr[:, None]) / tau)).sum()
            opt.zero_grad()
            (-obj).backward()
            opt.step()
            if it % 20 == 19:
                consider(torch.nn.functional.normalize(v.detach(), dim=1))
    return best_v, Wev.gather(1, topk_idx(best_v)).sum(1), topk_idx(best_v)


def recall(top: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return (top[:, :, None] == targets[:, None, :]).any(1).float().mean(1)


def run(data_dir: Path, args, dev) -> pd.DataFrame:
    t0 = time.time()
    ds = load(data_dir)
    users, val = ds['users'], ds['val']
    U = len(users) if args.limit_users is None else min(args.limit_users, len(users))
    ds['users'], ds['val'] = users.iloc[:U].reset_index(drop=True), val.iloc[:U].reset_index(drop=True)
    users, val = ds['users'], ds['val']
    E = torch.tensor(ds['emb'], device=dev)
    Wsel, Wev = inclusion_weights(ds, args.sims, dev, args.seed)
    hist = torch.tensor(np.stack(val['seq'].to_numpy()), device=dev)
    targets = torch.tensor(np.stack(val['targets'].to_numpy()), device=dev)
    pts = [np.asarray(p) / np.linalg.norm(np.asarray(p), axis=1, keepdims=True) for p in users['points']]
    p_a = torch.tensor(np.stack([p[0] for p in pts]), device=dev, dtype=torch.float32)
    p_b = torch.tensor(np.stack([p[-1] for p in pts]), device=dev, dtype=torch.float32)
    mid = torch.tensor(np.stack([(np.asarray(w)[:, None] * p).sum(0) for w, p in zip(users['weights'], pts)]),
                       device=dev, dtype=torch.float32)
    mid = torch.nn.functional.normalize(mid, dim=1)

    res = {k: [] for k in ('vstar', 'vlin', 'r_or', 'r_lin', 'r_onemode')}
    for s in range(0, U, args.chunk):
        sl = slice(s, s + args.chunk)
        hm = torch.zeros(Wsel[sl].shape, dtype=torch.bool, device=dev).scatter_(1, hist[sl], True)
        ws, we = Wsel[sl].masked_fill(hm, 0), Wev[sl].masked_fill(hm, 0)
        top_or = ws.topk(K, 1).indices
        res['vstar'].append(we.gather(1, top_or).sum(1))
        _, vlin, top_lin = best_linear(E, ws, we, hm, [mid[sl], p_a[sl], p_b[sl]], args.steps)
        res['vlin'].append(vlin)
        res['r_or'].append(recall(top_or, targets[sl]))
        res['r_lin'].append(recall(top_lin, targets[sl]))
        s_a = (p_a[sl] @ E.T).masked_fill(hm, -torch.inf)
        res['r_onemode'].append(we.gather(1, s_a.topk(K, 1).indices).sum(1))     # v = личная точка моды A
        print(f'  {data_dir.name}: {min(s + args.chunk, U)}/{U}, {time.time() - t0:.0f} с', flush=True)
    r = {k: torch.cat(v).cpu().numpy() for k, v in res.items()}
    G = r['vstar'] - r['vlin']

    groups = {f'двухмод. Δ={d}°': ((users['kind'] == 'bimodal') & (users['delta'] == d)).to_numpy()
              for d in sorted(users.loc[users['kind'] == 'bimodal', 'delta'].unique())}
    groups['двухмод. все'] = (users['kind'] == 'bimodal').to_numpy()
    groups['одномод.'] = (users['kind'] == 'unimodal').to_numpy()
    rows = []
    for name, m in groups.items():
        rows.append({'данные': data_dir.name.replace('synthetic_', ''), 'группа': name, 'польз.': int(m.sum()),
                     'V*': r['vstar'][m].mean(), 'V_lin ≥': r['vlin'][m].mean(),
                     'V(v = p_A)': r['r_onemode'][m].mean(),
                     'G ≤': G[m].mean(), 'G/V*': G[m].mean() / r['vstar'][m].mean(),
                     'доля G≈0': (G[m] <= 1e-3 * r['vstar'][m]).mean(),
                     'Recall@50 оракул': r['r_or'][m].mean(), 'Recall@50 лучший v': r['r_lin'][m].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_dirs', nargs='+', type=Path)
    ap.add_argument('--sims', type=int, default=2000, help='сэмплов Монте-Карло в каждой половине (κ < ∞)')
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--chunk', type=int, default=2000)
    ap.add_argument('--limit-users', type=int)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    dev = torch.device('cuda')
    df = pd.concat([run(d, args, dev) for d in args.data_dirs]).set_index(['данные', 'группа'])
    pd.set_option('display.width', 250)
    print(df.round(3).to_string())
    if args.out:
        df.to_csv(args.out)


if __name__ == '__main__':
    main()
