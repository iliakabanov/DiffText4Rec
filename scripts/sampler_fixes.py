"""
Исправления сэмплера COSMOS без переобучения: сохраняет ли цепочка историю.

A1 — старт с «исторического» x̂_0 (как SDEdit): x̂_0 = f(0, h, T−1), x_{t0} = √ᾱ_{t0}·x̂_0 + √(1−ᾱ_{t0})·ε, дальше DDPM вниз
     по той же сетке шагов.
A2 — полная цепочка из x_T ~ N(0, I) с шумом на шагах σ_i·η.

На пользователя S сэмплов; выдача по dot (ретривал модели). По каждому варианту:
    один сэмпл   — Recall@50 выдачи из соседей одного сэмпла, среднее по S сэмплам пользователя;
    частоты S    — Recall@50 по счётчикам округлённых сэмплов (усреднение по группам равных);
    среднее S    — Recall@50 по соседям среднего S сэмплов;
    разных       — число разных товаров среди S округлённых сэмплов;
    доля польз.  — 1 − E‖x − x̄_u‖² / E‖x − x̄‖²: доля дисперсии сэмплов, объяснённая пользователем.
Парный бутстреп Recall@50 одного сэмпла против полной цепочки (η = 1).

    python scripts/sampler_fixes.py --limit-users 200          # проверка
    python scripts/sampler_fixes.py                            # весь val
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from builders import load_model_config                       # noqa: E402
from data import build_dataloaders                            # noqa: E402
from frequencies import round_samples, tie_averaged_metrics   # noqa: E402
from models.cosmos import sample_context                      # noqa: E402

CONFIG = 'configs/toys_temporal/cosmos_text_z_mse.yaml'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--samples', type=int, default=32)
    ap.add_argument('--users-per-batch', type=int, default=64)
    ap.add_argument('--limit-users', type=int)
    ap.add_argument('--t0', nargs='+', type=int, default=[200, 400, 600, 800])
    ap.add_argument('--eta', nargs='+', type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument('--out', type=Path, help='CSV со сводкой')
    args = ap.parse_args()
    os.chdir(ROOT)
    dev = torch.device('cuda')
    spec, cfg = load_model_config(ROOT / CONFIG)
    model = spec.build(cfg).to(dev)
    model.load_state_dict(torch.load(Path(cfg.output.dir) / cfg.output.run_name / 'latest.pt', map_location=dev)['model_state'])
    model.eval()
    loader = build_dataloaders(cfg.data.data_dir, batch_size=args.users_per_batch, num_workers=0,
                               seq_len=cfg.data.max_seq_len, padding_idx=cfg.data.padding_idx, splits=('val',))['val']
    n_users = min(args.limit_users or len(loader.dataset), len(loader.dataset))
    E, proc, den = model.items.table, model.process, model.denoiser
    d, T, S = E.shape[1], proc.T, args.samples

    grid = torch.unique(torch.linspace(0, T - 1, cfg.eval.num_sample_steps, device=dev).round().long())
    ac = proc.alphas_cumprod[grid]
    acp = torch.cat([ac.new_ones(1), ac[:-1]])
    bt = 1.0 - ac / acp
    cx0, cxt = acp.sqrt() * bt / (1.0 - ac), (1.0 - bt).sqrt() * (1.0 - acp) / (1.0 - ac)
    sig = ((1.0 - acp) / (1.0 - ac) * bt).clamp(min=1e-20).sqrt()

    def run(ctx, x, start: int, eta: float):
        for i in reversed(range(start + 1)):
            x0 = den.guided(x, ctx, proc.tau(grid[i].expand(x.shape[0])), 0.0)
            x = cx0[i] * x0 + cxt[i] * x
            if i > 0 and eta > 0:
                x = x + eta * sig[i] * torch.randn_like(x)
        return x

    variants = {}
    for t0 in sorted(args.t0):
        i0 = int((grid - t0).abs().argmin())
        variants[f'A1 старт с x̂₀ при t₀={int(grid[i0])}'] = ('sdedit', i0, 1.0)
    for eta in args.eta:
        variants[f'A2 η={eta:g}'] = ('eta', len(grid) - 1, eta)

    per_user = {k: {'one': [], 'freq': [], 'mean': [], 'distinct': []} for k in variants}
    var_acc = {k: np.zeros(3) for k in variants}             # Σ within, Σ‖x‖², count; Σx — отдельно
    sum_x = {k: torch.zeros(d, device=dev, dtype=torch.double) for k in variants}
    t_start = time.time()
    with torch.no_grad():
        done = 0
        for bi, batch in enumerate(loader):
            if done >= n_users:
                break
            take = min(batch['history'].shape[0], n_users - done)
            h, m, t = (batch[k][:take].to(dev) for k in ('history', 'mask', 'targets'))
            base = model.encode_history(h, m)
            ctx = den.cached(sample_context(base, S))                          # строки u·S + s
            x_hat = den.guided(torch.zeros(take, d, device=dev), base,
                               proc.tau(torch.full((take,), T - 1, device=dev)), 0.0).repeat_interleave(S, 0)
            t_rep = t.repeat_interleave(S, 0)
            for vi, (name, (kind, i0, eta)) in enumerate(variants.items()):
                torch.manual_seed(10_000 * bi + vi)
                if kind == 'sdedit':
                    x = ac[i0].sqrt() * x_hat + (1 - ac[i0]).sqrt() * torch.randn_like(x_hat)
                else:
                    x = torch.randn(take * S, d, device=dev)
                x = run(ctx, x, i0, eta)                                       # (take·S, d)
                xs = x.view(take, S, d)
                one = tie_averaged_metrics(x @ E.T, t_rep, (50,))['Recall@50'].view(take, S)
                per_user[name]['one'].append(one.nanmean(1).cpu().numpy())
                nearest = round_samples(xs.transpose(0, 1), E, 'dot').T              # (take, S)
                counts = torch.zeros(take, E.shape[0], device=dev).scatter_add_(1, nearest, torch.ones_like(nearest, dtype=torch.float))
                per_user[name]['freq'].append(tie_averaged_metrics(counts, t, (50,))['Recall@50'].cpu().numpy())
                per_user[name]['mean'].append(tie_averaged_metrics(xs.mean(1) @ E.T, t, (50,))['Recall@50'].cpu().numpy())
                per_user[name]['distinct'].append((counts > 0).sum(1).float().cpu().numpy())
                xd = xs.double()
                var_acc[name] += [float(((xd - xd.mean(1, keepdim=True)) ** 2).sum()), float((xd ** 2).sum()), take * S]
                sum_x[name] += xd.sum((0, 1))
            done += take
            if bi % 10 == 0:
                print(f'батч {bi + 1}, пользователей {done}/{n_users}, {time.time() - t_start:.0f} с', flush=True)

    rows, ref = [], None
    res = {k: {kk: np.concatenate(vv) for kk, vv in v.items()} for k, v in per_user.items()}
    ref = res['A2 η=1']['one'] if 'A2 η=1' in res else None
    valid = ~np.isnan(next(iter(res.values()))['one'])
    idx = np.random.default_rng(0).integers(0, valid.sum(), (4000, valid.sum()))
    for name, r in res.items():
        within, sq, cnt = var_acc[name]
        total = sq / cnt - float((sum_x[name] / cnt).pow(2).sum())
        row = {'вариант': name, 'один сэмпл': np.nanmean(r['one']), f'частоты {S}': np.nanmean(r['freq']),
               f'среднее {S}': np.nanmean(r['mean']), 'разных товаров': r['distinct'].mean(),
               'доля польз.': 1 - (within / cnt) / total}
        if ref is not None:
            diff = (r['one'] - ref)[valid]
            boot = diff[idx].mean(1)
            row['один − η=1'] = f'{diff.mean():+.4f} [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]'
        rows.append(row)
    df = pd.DataFrame(rows).set_index('вариант')
    pd.set_option('display.width', 250)
    print(f'\nпользователей {n_users}, сэмплов на пользователя {S}, время {time.time() - t_start:.0f} с')
    print(df.round(4).to_string())
    if args.out:
        df.to_csv(args.out)


if __name__ == '__main__':
    main()
