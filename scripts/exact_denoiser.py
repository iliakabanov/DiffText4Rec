"""
DDPM COSMOS с точным денойзером вместо сети: проверяет, исправна ли сама процедура сэмплирования.

Если x_0 = e_i с вероятностью p_i(h), то точный x_0-денойзер
    D*(x_t, h, t) = Σ_i r_i e_i,   r_i ∝ p_i(h) · exp(−‖x_t − √ᾱ_t e_i‖² / 2(1 − ᾱ_t)).
p(h) — softmax SASRec CE (z_dot, best.pt), та же z-таблица товаров, тот же DDPM и та же сетка шагов, что у COSMOS.
Сэмпл — товар argmax r на последнем шаге (t = 0: r почти one-hot).

Если цепочка точна, частоты сэмплов → p(h), и Recall@50 частот ≈ Recall@50 частот прямых сэмплов из softmax
при том же M (multinomial). Разрыв — ошибка процедуры (дискретизации), а не сети.

Метрики (Recall@50, весь val или --limit-users):
    один сэмпл   — выдача по ⟨x, e⟩ одного сэмпла, среднее по M сэмплам пользователя (как у COSMOS);
    частоты      — выдача по счётчикам M сэмплов цепочки; softmax M — то же для M прямых сэмплов из p(h);
    E p(сэмпла) / Σp² — средняя p(h) выбранных товаров к её значению у точного сэмплера (1 — без смещения;
                   < 1 — цепочка слишком плоская, > 1 — слишком острая);
    доля польз.  — 1 − E‖x − x̄_u‖² / E‖x − x̄‖²; max r при t=0 — насколько последний шаг one-hot.

    python scripts/exact_denoiser.py --limit-users 50 --samples 100 --steps 50 1000     # проверка
    python scripts/exact_denoiser.py --samples 1000 --steps 50                          # весь val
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
from frequencies import tie_averaged_metrics                  # noqa: E402

PRIOR_CONFIG = 'configs/toys_temporal/sasrec_text_z_dot.yaml'
COSMOS_CONFIG = 'configs/toys_temporal/cosmos_text_z_mse.yaml'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--samples', type=int, default=1000, help='M сэмплов на пользователя')
    ap.add_argument('--steps', nargs='+', type=int, default=[50], help='число шагов сетки DDPM')
    ap.add_argument('--rows', type=int, default=4000, help='сэмплов в одном проходе (память: rows × n_items)')
    ap.add_argument('--limit-users', type=int)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, help='CSV со сводкой')
    args = ap.parse_args()
    os.chdir(ROOT)
    dev = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False

    spec, cfg = load_model_config(ROOT / PRIOR_CONFIG)
    sas = spec.build(cfg).to(dev)
    sas.load_state_dict(torch.load(Path(cfg.output.dir) / cfg.output.run_name / 'best.pt', map_location=dev)['model_state'])
    sas.eval()
    cspec, ccfg = load_model_config(ROOT / COSMOS_CONFIG)
    proc = cspec.build(ccfg).process.to(dev)
    E = sas._item_table().float().detach()
    sqn = (E ** 2).sum(1)
    N, d, T, M = E.shape[0], E.shape[1], proc.T, args.samples
    ub = max(1, args.rows // M)                                         # пользователей в проходе
    loader = build_dataloaders(cfg.data.data_dir, batch_size=ub, num_workers=0, seq_len=cfg.data.max_seq_len,
                               padding_idx=cfg.data.padding_idx, splits=('val',))['val']
    n_users = min(args.limit_users or len(loader.dataset), len(loader.dataset))

    def coefs(n):
        grid = torch.unique(torch.linspace(0, T - 1, n, device=dev).round().long())
        ac = proc.alphas_cumprod[grid].double()
        acp = torch.cat([ac.new_ones(1), ac[:-1]])
        bt = 1 - ac / acp
        return (grid, ac.float(), (acp.sqrt() * bt / (1 - ac)).float(),
                ((1 - bt).sqrt() * (1 - acp) / (1 - ac)).float(), ((1 - acp) / (1 - ac) * bt).clamp(min=1e-20).sqrt().float())

    sched = {n: coefs(n) for n in args.steps}

    def chain(logp, n):
        """logp (u, N) → товары (u, M), финальные x (u, M, d), max r на последнем шаге (u, M)."""
        grid, ac, cx0, cxt, sig = sched[n]
        u = logp.shape[0]
        x = torch.randn(u, M, d, device=dev)
        for i in reversed(range(len(grid))):
            a = ac[i]
            s = (a.sqrt() * (x @ E.T) - a * sqn / 2) / (1 - a) + logp[:, None, :]      # (u, M, N)
            r = torch.softmax(s, -1)
            x0 = r @ E
            x = cx0[i] * x0 + cxt[i] * x
            if i > 0:
                x = x + sig[i] * torch.randn_like(x)
        top, item = r.max(-1)
        return item, x, top

    acc = {n: {'one': [], 'freq': [], 'ep': [], 'top_r': [], 'distinct': []} for n in args.steps}
    acc_ref = {'exact': [], 'mult': [], 'sum_p2': []}
    var = {n: [0.0, 0.0, 0, torch.zeros(d, device=dev, dtype=torch.double)] for n in args.steps}
    g = torch.Generator(device=dev).manual_seed(args.seed)
    torch.manual_seed(args.seed)
    t_start, done = time.time(), 0
    with torch.no_grad():
        for bi, b in enumerate(loader):
            if done >= n_users:
                break
            take = min(b['history'].shape[0], n_users - done)
            h, m, t = (b[k][:take].to(dev) for k in ('history', 'mask', 'targets'))
            logits = sas._ce_logits(sas(h, m)).float() / sas.temperature
            logp = torch.log_softmax(logits, -1)
            p = logp.exp()
            acc_ref['exact'].append(tie_averaged_metrics(logits, t, (50,))['Recall@50'].cpu().numpy())
            draws = torch.multinomial(p, M, replacement=True, generator=g)
            cnt = torch.zeros_like(p).scatter_add_(1, draws, torch.ones_like(draws, dtype=torch.float))
            acc_ref['mult'].append(tie_averaged_metrics(cnt, t, (50,))['Recall@50'].cpu().numpy())
            sp2 = (p ** 2).sum(1)
            acc_ref['sum_p2'].append(sp2.cpu().numpy())
            for n in args.steps:
                item, x, top = chain(logp, n)
                one = tie_averaged_metrics((x @ E.T).view(take * M, N), t.repeat_interleave(M, 0), (50,))['Recall@50']
                acc[n]['one'].append(one.view(take, M).nanmean(1).cpu().numpy())
                cnt = torch.zeros_like(p).scatter_add_(1, item, torch.ones_like(item, dtype=torch.float))
                acc[n]['freq'].append(tie_averaged_metrics(cnt, t, (50,))['Recall@50'].cpu().numpy())
                acc[n]['ep'].append((p.gather(1, item).mean(1) / sp2).cpu().numpy())
                acc[n]['top_r'].append(top.mean(1).cpu().numpy())
                acc[n]['distinct'].append((cnt > 0).sum(1).float().cpu().numpy())
                xd = x.double()
                v = var[n]
                v[0] += float(((xd - xd.mean(1, keepdim=True)) ** 2).sum())
                v[1] += float((xd ** 2).sum())
                v[2] += take * M
                v[3] += xd.sum((0, 1))
            done += take
            if bi % 25 == 0:
                el = time.time() - t_start
                print(f'пользователей {done}/{n_users}, {el:.0f} с, осталось ≈ {el / done * (n_users - done) / 60:.1f} мин',
                      flush=True)

    ref = {k: np.concatenate(v) for k, v in acc_ref.items()}
    valid = ~np.isnan(ref['exact'])
    nv = int(valid.sum())
    idx = np.random.default_rng(0).integers(0, nv, (4000, nv))

    def ci(x):
        x = x[valid]
        boot = x[idx].mean(1)
        return f'{x.mean() * 100:.2f} [{np.percentile(boot, 2.5) * 100:.2f}; {np.percentile(boot, 97.5) * 100:.2f}]'

    rows = [{'вариант': 'SASRec CE, точный softmax', 'Recall@50, %': ci(ref['exact'])},
            {'вариант': f'SASRec CE, частоты M={M} прямых сэмплов', 'Recall@50, %': ci(ref['mult']),
             'E p(сэмпла) / Σp²': 1.0}]
    for n in args.steps:
        r = {k: np.concatenate(v) for k, v in acc[n].items()}
        within, sq, cnt_, sx = var[n]
        total = sq / cnt_ - float((sx / cnt_).pow(2).sum())
        rows.append({'вариант': f'точный денойзер, {len(sched[n][0])} шагов, частоты M={M}',
                     'Recall@50, %': ci(r['freq']),
                     'частоты − softmax M, п.п.': ci(r['freq'] - ref['mult']),
                     'один сэмпл, %': ci(r['one']),
                     'E p(сэмпла) / Σp²': float(np.mean(r['ep'])), 'разных из M': float(r['distinct'].mean()),
                     'доля польз.': 1 - (within / cnt_) / total, 'max r при t=0': float(r['top_r'].mean())})
    df = pd.DataFrame(rows).set_index('вариант')
    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 20)
    print(f'\nпользователей {n_users} (с ответами {nv}), M={M}, время {time.time() - t_start:.0f} с')
    print(df.round(4).to_string())
    if args.out:
        df.to_csv(args.out)


if __name__ == '__main__':
    main()
