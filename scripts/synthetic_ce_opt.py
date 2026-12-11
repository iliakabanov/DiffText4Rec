"""
Синтетика: что дают популяционные оптимумы одновекторных лоссов при точном w(h) (см. scripts/synthetic_G.py).

    CE-оптимум  — v* = argmin_v −Σ_i w̃_i log softmax(⟨v, e⟩)_i по непросмотренным (w̃ = w / Σw): идеально обученный
                  SASRec CE при данном h. Задача выпуклая; Adam (разгон) + демпфированный Ньютон, контроль ‖∇‖.
    MSE-оптимум — μ_w = Σ_i w̃_i e_i (идеально обученный SASRec MSE), выдача по dot и по cosine.
Ожидаемый Recall@50 = Σ_{top-50} w (по независимой половине Монте-Карло), рядом V*, лучший найденный v и G.

    python scripts/synthetic_ce_opt.py data/processed/synthetic_between data/processed/synthetic_random \
        data/processed/synthetic_between_uniform data/processed/synthetic_random_uniform
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from synthetic_checks import load                 # noqa: E402
from synthetic_G import K, inclusion_weights       # noqa: E402


def ce_optimum(E, wn, hm, adam_steps: int, newton_steps: int):
    """Минимизатор взвешенной CE по v для каждого пользователя; (v, относительная норма градиента)."""
    v = torch.zeros(wn.shape[0], E.shape[1], device=E.device, requires_grad=True)
    opt = torch.optim.Adam([v], lr=0.1)
    for _ in range(adam_steps):
        s = (v @ E.T).masked_fill(hm, -torch.inf)
        loss = -(wn * torch.log_softmax(s, 1).masked_fill(hm, 0)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    v = v.detach().double()
    Ed, w = E.double(), wn.double()

    def f_only(v):
        s = (v @ Ed.T).masked_fill(hm, -torch.inf)
        return -(w * torch.log_softmax(s, 1).masked_fill(hm, 0)).sum(1)

    def f_grad_hess(v, hess=True):
        s = (v @ Ed.T).masked_fill(hm, -torch.inf)
        p = torch.softmax(s, 1)
        f = -(w * torch.log_softmax(s, 1).masked_fill(hm, 0)).sum(1)
        mu_p, mu_w = p @ Ed, w @ Ed
        g = mu_p - mu_w                                                        # ∇ = E_p[e] − E_w[e]
        if not hess:
            return f, g, None
        H = torch.stack([(Ed.T * pu) @ Ed for pu in p]) - mu_p[:, :, None] * mu_p[:, None, :]
        return f, g, H

    for _ in range(newton_steps):
        f, g, H = f_grad_hess(v)
        step = torch.linalg.solve(H + 1e-9 * torch.eye(E.shape[1], device=E.device, dtype=torch.float64), g)
        t = torch.ones(v.shape[0], 1, device=E.device, dtype=torch.float64)
        for _ in range(20):                                                    # backtracking по пользователям
            f_new = f_only(v - t * step)
            bad = (f_new > f - 1e-4 * t[:, 0] * (g * step).sum(1)) | ~torch.isfinite(f_new)
            if not bad.any():
                break
            t[bad] /= 2
        v = v - t * step
    _, g, _ = f_grad_hess(v, hess=False)
    return v.float(), (g.norm(dim=1) / (wn.double() @ Ed).norm(dim=1)).float()


def run(data_dir: Path, args, dev) -> pd.DataFrame:
    t0 = time.time()
    ds = load(data_dir)
    if args.limit_users:
        ds['users'] = ds['users'].iloc[:args.limit_users].reset_index(drop=True)
        ds['val'] = ds['val'].iloc[:args.limit_users].reset_index(drop=True)
    users, val = ds['users'], ds['val']
    U = len(users)
    E = torch.tensor(ds['emb'], device=dev)
    Wsel, Wev = inclusion_weights(ds, args.sims, dev, args.seed)
    # подстановка по истории: личная точка моды = нормированное среднее товаров истории из её кластера,
    # вес моды = доля истории в ней (кластеры мод известны: история целиком из них)
    item_cluster = ds['items']['cluster'].to_numpy()
    pts_h, wts_h = [], []
    for clusters, points, hist_u in zip(users['clusters'], users['points'], val['seq']):
        hc = item_cluster[np.asarray(hist_u)]
        P, Wm = [], []
        for c, p in zip(clusters, points):
            sel = np.asarray(hist_u)[hc == c]
            P.append(ds['emb'][sel].mean(0) / np.linalg.norm(ds['emb'][sel].mean(0)) if len(sel) else np.asarray(p))
            Wm.append(max(len(sel), 1e-3))
        pts_h.append(np.stack(P).astype(np.float32))
        wts_h.append(list(np.asarray(Wm) / np.sum(Wm)))
    ds_h = dict(ds, users=users.assign(points=pts_h, weights=wts_h))
    Wh, _ = inclusion_weights(ds_h, args.sims, dev, args.seed + 10)
    hist = torch.tensor(np.stack(val['seq'].to_numpy()), device=dev)
    res = {k: [] for k in ('vstar', 'ce', 'mu_dot', 'mu_cos', 'gnorm', 'ce_norm', 'vstar_h', 'ce_h')}
    En = torch.nn.functional.normalize(E, dim=1)
    for s in range(0, U, args.chunk):
        sl = slice(s, s + args.chunk)
        hm = torch.zeros(Wsel[sl].shape, dtype=torch.bool, device=dev).scatter_(1, hist[sl], True)
        ws, we = Wsel[sl].masked_fill(hm, 0), Wev[sl].masked_fill(hm, 0)
        wn = ws / ws.sum(1, keepdim=True)
        V = lambda scores: we.gather(1, scores.masked_fill(hm, -torch.inf).topk(K, 1).indices).sum(1)
        res['vstar'].append(we.gather(1, ws.topk(K, 1).indices).sum(1))
        v, gn = ce_optimum(E, wn, hm, args.adam_steps, args.newton_steps)
        res['ce'].append(V(v @ E.T))
        res['gnorm'].append(gn)
        res['ce_norm'].append(v.norm(dim=1))
        mu = wn @ E
        res['mu_dot'].append(V(mu @ E.T))
        res['mu_cos'].append(V(torch.nn.functional.normalize(mu, dim=1) @ En.T))
        wh = Wh[sl].masked_fill(hm, 0)
        res['vstar_h'].append(V(wh))                                            # top-50 по w из истории
        vh, _ = ce_optimum(E, wh / wh.sum(1, keepdim=True), hm, args.adam_steps, args.newton_steps)
        res['ce_h'].append(V(vh @ E.T))
        print(f'  {data_dir.name}: {min(s + args.chunk, U)}/{U}, {time.time() - t0:.0f} с', flush=True)
    r = {k: torch.cat(v).cpu().numpy() for k, v in res.items()}
    groups = {f'двухмод. Δ={d}°': ((users['kind'] == 'bimodal') & (users['delta'] == d)).to_numpy()
              for d in sorted(users.loc[users['kind'] == 'bimodal', 'delta'].unique())}
    groups['двухмод. все'] = (users['kind'] == 'bimodal').to_numpy()
    groups['одномод.'] = (users['kind'] == 'unimodal').to_numpy()
    return pd.DataFrame([{'данные': data_dir.name.replace('synthetic_', ''), 'группа': n, 'польз.': int(m.sum()),
                          'V*': r['vstar'][m].mean(), 'V(CE-оптимум)': r['ce'][m].mean(),
                          'V(μ_w, dot)': r['mu_dot'][m].mean(), 'V(μ_w, cos)': r['mu_cos'][m].mean(),
                          'V*, точки по истории': r['vstar_h'][m].mean(),
                          'V(CE-опт.), точки по истории': r['ce_h'][m].mean(),
                          '‖v_CE‖': r['ce_norm'][m].mean(), 'отн. ‖∇‖ max': r['gnorm'][m].max()}
                         for n, m in groups.items()])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_dirs', nargs='+', type=Path)
    ap.add_argument('--sims', type=int, default=2000)
    ap.add_argument('--adam-steps', type=int, default=200)
    ap.add_argument('--newton-steps', type=int, default=15)
    ap.add_argument('--chunk', type=int, default=500)
    ap.add_argument('--limit-users', type=int)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    dev = torch.device('cuda')
    df = pd.concat([run(d, args, dev) for d in args.data_dirs]).set_index(['данные', 'группа'])
    pd.set_option('display.width', 250)
    print(df.round(4).to_string())
    if args.out:
        df.to_csv(args.out)


if __name__ == '__main__':
    main()
