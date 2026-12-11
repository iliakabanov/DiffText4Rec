"""
Синтетика: «идеальный один сэмпл» — товар i ~ q(· | h) из настоящего распределения следующего ответа, запрос v = e_i,
выдача — top-50 непросмотренных по ⟨e_i, e⟩ (соседи сэмпла). Так ранжирует диффузия по одному сэмплу, если бы её
сэмплы были точными.

q(i | h) = Σ_m π_m · softmax_{i ∈ мода m, непросмотр.}(cos(e_i, p_m)/κ) — распределение одного ответа по генератору
(личные точки p_m из генератора). Метрики (двухмодальные / одномодальные):
    ожидаемый Recall@50 = Σ_{top-50} w (w — вероятности включения в F_u из scripts/synthetic_G.py),
    фактический Recall@50 по настоящим F_u; среднее по --samples сэмплам на пользователя.
Рядом V* (top-50 по w) и выдача по частотам M = --samples сэмплов из q (точный сэмплер + частоты).

    python scripts/synthetic_one_sample.py data/processed/synthetic_between data/processed/synthetic_random \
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

from make_synthetic import log_mode_weights       # noqa: E402
from synthetic_checks import load                 # noqa: E402
from synthetic_G import K, inclusion_weights       # noqa: E402


def answer_distribution(ds: dict, dev) -> torch.Tensor:
    """q (U, N): распределение одного ответа по генератору среди непросмотренных."""
    users, val, emb, kappa = ds['users'], ds['val'], ds['emb'], ds['params']['kappa']
    item_cluster = ds['items']['cluster'].to_numpy()
    members = {c: np.flatnonzero(item_cluster == c) for c in np.unique(item_cluster)}
    q = np.zeros((len(users), len(emb)), dtype=np.float64)
    for u, (clusters, weights, points, hist) in enumerate(zip(users['clusters'], users['weights'], users['points'],
                                                              val['seq'])):
        seen = set(hist)
        for c, pi, p in zip(clusters, weights, points):
            idx = np.array([i for i in members[c] if i not in seen])
            lw = log_mode_weights(ds['params'], ds['items'], emb, idx, np.asarray(p))
            w = np.exp(lw - lw.max())
            q[u, idx] += pi * w / w.sum()
    return torch.tensor(q, device=dev, dtype=torch.float32)


def run(data_dir: Path, args, dev) -> pd.DataFrame:
    t0 = time.time()
    ds = load(data_dir)
    if args.limit_users:
        ds['users'] = ds['users'].iloc[:args.limit_users].reset_index(drop=True)
        ds['val'] = ds['val'].iloc[:args.limit_users].reset_index(drop=True)
    users, val = ds['users'], ds['val']
    U, S = len(users), args.samples
    E = torch.tensor(ds['emb'], device=dev)
    _, W = inclusion_weights(ds, args.sims, dev, args.seed)
    q = answer_distribution(ds, dev)
    hist = torch.tensor(np.stack(val['seq'].to_numpy()), device=dev)
    targets = torch.tensor(np.stack(val['targets'].to_numpy()), device=dev)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    res = {k: [] for k in ('vstar', 'one_V', 'one_R', 'freq_V', 'freq_R', 'self_cluster')}
    item_cluster = torch.tensor(ds['items']['cluster'].to_numpy(), device=dev)
    for s in range(0, U, args.chunk):
        sl = slice(s, s + args.chunk)
        u = q[sl].shape[0]
        hm = torch.zeros(q[sl].shape, dtype=torch.bool, device=dev).scatter_(1, hist[sl], True)
        w = W[sl].masked_fill(hm, 0)
        res['vstar'].append(w.topk(K, 1).values.sum(1))
        draws = torch.multinomial(q[sl], S, replacement=True, generator=g)                  # (u, S)
        d1 = draws[:, :args.one_samples]                                                     # один сэмпл — по первым
        s1 = d1.shape[1]
        scores = torch.einsum('usd,nd->usn', E[d1], E).masked_fill(hm[:, None, :], -torch.inf)
        top = scores.topk(K, -1).indices                                                     # (u, s1, K)
        res['one_V'].append(w.gather(1, top.view(u, -1)).view(u, s1, K).sum(-1).mean(1))
        hit = (top[..., None] == targets[sl][:, None, None, :]).any(2).float().mean(-1)     # (u, s1)
        res['one_R'].append(hit.mean(1))
        # доля top-50 из кластера самого сэмпла
        res['self_cluster'].append((item_cluster[top] == item_cluster[d1][..., None]).float().mean((1, 2)))
        cnt = torch.zeros_like(q[sl]).scatter_add_(1, draws, torch.ones_like(draws, dtype=torch.float))
        cnt = cnt + 1e-6 * torch.rand(cnt.shape, device=dev, generator=g)                  # ничьи — случайно
        ftop = cnt.masked_fill(hm, -torch.inf).topk(K, 1).indices
        res['freq_V'].append(w.gather(1, ftop).sum(1))
        res['freq_R'].append((ftop[:, :, None] == targets[sl][:, None, :]).any(1).float().mean(1))
        print(f'  {data_dir.name}: {min(s + args.chunk, U)}/{U}, {time.time() - t0:.0f} с', flush=True)
    r = {k: torch.cat(v).cpu().numpy() for k, v in res.items()}
    groups = {'двухмод.': (users['kind'] == 'bimodal').to_numpy(), 'одномод.': (users['kind'] == 'unimodal').to_numpy()}
    return pd.DataFrame([{'данные': data_dir.name.replace('synthetic_', ''), 'группа': n, 'польз.': int(m.sum()),
                          'V*': r['vstar'][m].mean(),
                          'один сэмпл: ожид.': r['one_V'][m].mean(), 'один сэмпл: факт.': r['one_R'][m].mean(),
                          'доля top-50 из кластера сэмпла': r['self_cluster'][m].mean(),
                          f'частоты M={S}: ожид.': r['freq_V'][m].mean(), f'частоты M={S}: факт.': r['freq_R'][m].mean()}
                         for n, m in groups.items()])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_dirs', nargs='+', type=Path)
    ap.add_argument('--samples', type=int, default=32, help='M сэмплов для частот')
    ap.add_argument('--one-samples', type=int, default=32, help='сколько из них брать для метрик одного сэмпла')
    ap.add_argument('--sims', type=int, default=2000)
    ap.add_argument('--chunk', type=int, default=250)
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
