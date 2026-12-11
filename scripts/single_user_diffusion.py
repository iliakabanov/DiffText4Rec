"""
Опыт «один пользователь»: выучит ли COSMOS-диффузия распределение ответов одного пользователя, если обучать её
только на нём, со свежими сэмплами из его настоящего q(· | h)?

Синтетика (по умолчанию synthetic_between, gauss). Для каждого выбранного пользователя val:
    свежая модель той же архитектуры (configs/synthetic/cosmos_between.yaml, без чекпойнта), условие — его история
    (фиксирована), на каждом шаге батч таргетов i ~ q(· | h); лосс — тот же DDPM-MSE без префиксов;
    оценка по ходу обучения и в конце: M сэмплов DDPM (шагов — eval.num_sample_steps), округление по dot.
Сравнение на том же пользователе: обученная на всех модель (latest.pt) и точный сэмплер (M прямых сэмплов из q).

Метрики по M сэмплам:
    разных         — число разных товаров;
    TV             — ½ Σ |частота − q| (у точного сэмплера — только шум конечного M);
    V частот       — ожидаемый Recall@50 выдачи по частотам: Σ w по top-50 (ничьи — случайно), w — вероятности
                     включения в F_u (scripts/synthetic_G.py);
    в пике         — доля сэмплов в 22 товарах с наибольшим q (≈ два пика по ~11 эффективных товаров);
    A / B / M      — доли сэмплов в кластерах своей тройки (у одномодального — A = своя мода).

    python scripts/single_user_diffusion.py --steps 2000             # проверка
    python scripts/single_user_diffusion.py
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from builders import load_model_config                       # noqa: E402
from data import build_dataloaders                            # noqa: E402
from frequencies import round_samples                         # noqa: E402
from synthetic_checks import load                             # noqa: E402
from synthetic_G import K, inclusion_weights                  # noqa: E402
from synthetic_one_sample import answer_distribution          # noqa: E402

CONFIG = 'configs/synthetic/cosmos_between.yaml'


def pick_users(users: pd.DataFrame) -> list[tuple[int, str]]:
    out = []
    for kind, delta in (('bimodal', 90), ('bimodal', 30), ('unimodal', None)):
        sel = users['kind'] == kind
        if delta is not None:
            sel &= users['delta'] == delta
        i = int(np.flatnonzero(sel.to_numpy())[0])
        out.append((i, f'двухмод. Δ={delta}°' if delta is not None else 'одномод.'))
    return out


@torch.no_grad()
def evaluate(model, h, m, q, w, hist_set, clusters, item_cluster, M, steps, g) -> dict:
    model.eval()
    x = model.sample_many(h, m, M, steps)                                   # (M, 1, d)
    idx = round_samples(x, model.items.table, 'dot')[:, 0]                  # (M,)
    return stats(idx, q, w, hist_set, clusters, item_cluster, M, g)


def stats(idx, q, w, hist_set, clusters, item_cluster, M, g) -> dict:
    N = q.shape[0]
    cnt = torch.zeros(N, device=q.device).scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.float))
    f = cnt / M
    score = (cnt + 1e-6 * torch.rand(N, device=q.device, generator=g)).masked_fill(hist_set, -torch.inf)
    top = score.topk(K).indices
    peak = q.topk(22).indices
    cl = item_cluster[idx]
    row = {'разных': int((cnt > 0).sum()), 'TV': float(0.5 * (f - q).abs().sum()), 'V частот': float(w[top].sum()),
           'в пике': float(f[peak].sum()), 'в истории': float(f[hist_set].sum())}
    names = ['A', 'B', 'M'] if len(clusters) == 3 else ['A']
    for name, c in zip(names, clusters):
        row[name] = float((cl == c).float().mean())
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=CONFIG, help='конфиг COSMOS на синтетике (данные — из него)')
    ap.add_argument('--steps', type=int, default=15_000, help='шагов обучения на пользователя')
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--M', type=int, default=1000)
    ap.add_argument('--eval-at', nargs='+', type=int, default=[1000, 3000, 7500, 15_000])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    os.chdir(ROOT)
    dev = torch.device('cuda')
    spec, cfg = load_model_config(ROOT / args.config)
    ds = load(Path(cfg.data.data_dir))
    loader = build_dataloaders(cfg.data.data_dir, batch_size=len(ds['val']), num_workers=0, seq_len=cfg.data.max_seq_len,
                               padding_idx=cfg.data.padding_idx, splits=('val',))['val']
    batch = next(iter(loader))
    item_cluster = torch.tensor(ds['items']['cluster'].to_numpy(), device=dev)
    steps_eval = cfg.eval.num_sample_steps
    g = torch.Generator(device=dev).manual_seed(args.seed)

    trained = spec.build(cfg).to(dev)
    trained.load_state_dict(torch.load(Path(cfg.output.dir) / cfg.output.run_name / 'latest.pt', map_location=dev)['model_state'])

    rows = []
    for ui, label in pick_users(ds['users']):
        t0 = time.time()
        sub = dict(ds, users=ds['users'].iloc[[ui]].reset_index(drop=True), val=ds['val'].iloc[[ui]].reset_index(drop=True))
        assert list(batch['history'][ui][batch['mask'][ui] > 0].numpy()) == list(sub['val']['seq'][0])
        q = answer_distribution(sub, dev)[0]
        w = inclusion_weights(sub, 4000, dev, args.seed)[1][0]
        h, m = batch['history'][ui:ui + 1].to(dev), batch['mask'][ui:ui + 1].to(dev)
        hist_set = torch.zeros(q.shape[0], dtype=torch.bool, device=dev)
        hist_set[torch.tensor(sub['val']['seq'][0], device=dev)] = True
        user = sub['users'].iloc[0]
        clusters = list(user['clusters']) + ([user['clusters'][1] + 1] if user['kind'] == 'bimodal' else [])
        n_eff = float(1 / (q ** 2).sum())
        base = {'пользователь': f'{label} (№{ui})', 'N_eff q': n_eff, 'V*': float(w.topk(K).values.sum())}
        add = lambda name, r: rows.append({**base, 'модель': name, **r})

        torch.manual_seed(args.seed)
        exact = torch.multinomial(q, args.M, replacement=True, generator=g)
        add(f'точный сэмплер, M={args.M}', stats(exact, q, w, hist_set, clusters, item_cluster, args.M, g))
        add('обучена на всех (latest.pt)', evaluate(trained, h, m, q, w, hist_set, clusters, item_cluster, args.M,
                                                    steps_eval, g))
        torch.manual_seed(args.seed)
        model = spec.build(cfg).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
        hb, mb = h.expand(args.batch, -1), m.expand(args.batch, -1)
        for step in range(1, args.steps + 1):
            model.train()
            tgt = torch.multinomial(q, args.batch, replacement=True, generator=g)
            loss = model._loss(model.encode_history(hb, mb), tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step in args.eval_at or step == args.steps:
                r = evaluate(model, h, m, q, w, hist_set, clusters, item_cluster, args.M, steps_eval, g)
                add(f'только этот пользователь, {step} шагов', {**r, 'loss': loss.item()})
                print(f'{label}: шаг {step}, loss {loss.item():.4f}, разных {r["разных"]}, TV {r["TV"]:.3f}, '
                      f'V {r["V частот"]:.3f}, {time.time() - t0:.0f} с', flush=True)
    df = pd.DataFrame(rows).set_index(['пользователь', 'модель'])
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    print(df.round(3).to_string())
    if args.out:
        df.to_csv(args.out)


if __name__ == '__main__':
    main()
