"""
Оценка моделей по чекпойнту на первых --users пользователях test (scripts/truth_split.py; те же 5000, что во всех
опытах с истинами и с учениками) — по реальным ответам (первые ≤ 5 книг после отсечки), выдача по всему каталогу,
товары истории не исключаются (как при обучении).

Метрики: HR, Recall и NDCG при K = 20 и 50 — по всем ответам, только по тёплым и только по новым книгам (пользователи
без таких ответов в соответствующее среднее не входят); доля новых книг в первых 50 выдачи.

Способы выдачи:
  SASRec-подобные (нет sample_many) — model.recommend (её retrieval_metric);
  генеративные (COSMOS и т. п.):
    «1 сэмпл»       — один сэмпл DDPM (eval.num_sample_steps шагов), 50 ближайших книг по каждой из --metrics;
    «10 сэмплов × 5» — первые 5 ближайших у каждого из 10 сэмплов, без повторов (как eval при обучении; его метрика);
    «шаг из нуля»   — x = 0, один вызов денойзера на самом шумном шаге t = T − 1 (τ = 1/T), его x̂_0 → 50 ближайших
                      по каждой из --metrics.
Сэмплинг — с сидом train.EVAL_SEED. Модели вида ученика (sasrec_distill) собираются без учителей.
Разность с --ref (её первым способом) — среднее и 95 % бутстреп-интервал по пользователям.

Выход: checkpoints/books_truth/eval_test<N>.csv (по пользователям: модель, способ, метрики) и сводка в stdout.

    python scripts/eval_test.py --models configs/books_temporal/sasrec_text_s1024_dot.yaml:best.pt \\
        configs/books_temporal/cosmos_text_s1024_mse.yaml:latest.pt configs/books_temporal/cosmos_text_z_mse.yaml:best.pt
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from builders import load_model_config                     # noqa: E402
from evaluate import slot_rankings                         # noqa: E402
from models.cosmos import sample_context                   # noqa: E402
from models.dreamrec import retrieve                       # noqa: E402
from teacher_calibrate import batches                      # noqa: E402
from train import EVAL_SEED, seeded                        # noqa: E402
from truths import test_users, warm_items                  # noqa: E402

K_LIST = (20, 50)


def load(spec_str: str, dev):
    """'конфиг[:чекпойнт]' → (модель, cfg, подпись)."""
    config, _, ckpt = spec_str.partition(':')
    ckpt = ckpt or 'best.pt'
    spec, cfg = load_model_config(ROOT / config)
    if hasattr(cfg.model, 'variant'):                              # ученик: учителя для оценки не нужны
        cfg.model.variant, cfg.model.init_checkpoint = 'A', None
    model = spec.build(cfg).to(dev)
    st = torch.load(Path(cfg.output.dir) / cfg.output.run_name / ckpt, map_location=dev)
    model.load_state_dict(st['model_state'])
    return model.eval(), cfg, f'{cfg.output.run_name}:{Path(ckpt).stem}@{st.get("epoch", "?")}'


@torch.no_grad()
def zero_step(model, history: torch.LongTensor, mask: torch.FloatTensor) -> torch.Tensor:
    """x̂_0 денойзера из x = 0 на самом шумном шаге t = T − 1 (первый шаг сэмплинга; шаг T модель не видела): (B, d).
    У DDPM τ = 1 − t/T (processes.DDPM.tau), так что это τ = 1/T, а не 1 (τ = 1 — почти чистый x)."""
    ctx = model.denoiser.cached(sample_context(model.encode_history(history, mask), 1))
    x = torch.zeros(int(ctx.rows.sum()), model.denoiser.d, device=history.device)
    tau = model.process.tau(torch.full((x.shape[0],), model.process.T - 1, device=history.device))
    return model.denoiser.guided(x, ctx, tau, 0.0)


def metrics(top: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
    """top (B, 50), targets (B, T) с −1 → HR / Recall / NDCG @20, @50 по пользователям (NaN без ответов)."""
    out = {}
    n = (targets >= 0).sum(1)
    nan = torch.full(n.shape, float('nan'), device=top.device)
    for k in K_LIST:
        hits = (top[:, :k, None] == targets[:, None, :]).any(-1).float()
        disc = 1.0 / torch.log2(torch.arange(k, device=top.device, dtype=torch.float) + 2)
        ideal = disc.cumsum(0)[n.clamp(min=1, max=k) - 1]
        ok = n > 0
        out[f'HR@{k}'] = torch.where(ok, (hits.sum(1) > 0).float(), nan)
        out[f'Recall@{k}'] = torch.where(ok, hits.sum(1) / n.clamp(min=1), nan)
        out[f'NDCG@{k}'] = torch.where(ok, (hits * disc).sum(1) / ideal, nan)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', required=True, help='конфиг[:чекпойнт], чекпойнт по умолчанию best.pt')
    ap.add_argument('--users', type=int, default=5000)
    ap.add_argument('--modes', nargs='+', default=['1 сэмпл', '10 сэмплов × 5', 'шаг из нуля'],
                    help='способы выдачи генеративных моделей')
    ap.add_argument('--metrics', nargs='+', default=['dot', 'cosine', 'l2'], help='близость для «1 сэмпл» и «шаг из нуля»')
    ap.add_argument('--ref', type=int, default=0, help='номер модели в --models — с ней считаются разности')
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.chdir(ROOT)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    users = test_users(args.users)
    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df').iloc[users].reset_index(drop=True)
    warm = torch.zeros(55926, dtype=torch.bool, device=dev)
    warm[torch.as_tensor(warm_items(), device=dev)] = True

    rows, order = [], []
    for spec_str in args.models:
        model, cfg, label = load(spec_str, dev)
        generative = hasattr(model, 'sample_many')
        print(f'{label}: {"генеративная" if generative else "одновекторная"}', flush=True)
        with seeded(EVAL_SEED, dev):
            for s, b in enumerate(batches(val, cfg.data.max_seq_len, cfg.data.padding_idx, args.bs, 'targets', dev)):
                uid = users[s * args.bs: s * args.bs + len(b['history'])]
                h, m, tg = b['history'], b['mask'], b['targets']
                tops = {}
                if not generative:
                    tops['выдача модели'] = model.recommend(h, m, top_k=50)
                else:
                    items = model.items.table
                    steps = cfg.eval.num_sample_steps
                    if '1 сэмпл' in args.modes or '10 сэмплов × 5' in args.modes:
                        x = model.sample_many(h, m, 10, steps).float()                 # (10, B, d)
                        if '1 сэмпл' in args.modes:
                            for met in args.metrics:
                                tops[f'1 сэмпл ({met})'] = retrieve(x[0], items, met, 50)
                        if '10 сэмплов × 5' in args.modes:
                            tops[f'10 сэмплов × 5 ({model.retrieval_metric})'] = \
                                slot_rankings(x, items, model.retrieval_metric, 5, (50,), None)[50].to(dev)
                    if 'шаг из нуля' in args.modes:
                        z = zero_step(model, h, m).float()
                        for met in args.metrics:
                            tops[f'шаг из нуля ({met})'] = retrieve(z, items, met, 50)
                for method, top in tops.items():
                    res = {'новых в top-50, %': (~warm[top]).float().mean(1) * 100}
                    for part, t in (('все', tg), ('тёплые', torch.where((tg >= 0) & warm[tg.clamp(min=0)], tg, -1)),
                                    ('новые', torch.where((tg >= 0) & ~warm[tg.clamp(min=0)], tg, -1))):
                        res.update({f'{k} {part}': v for k, v in metrics(top, t).items()})
                    for i, u in enumerate(uid):
                        rows.append({'модель': label, 'способ': method, 'польз.': int(u),
                                     **{k: float(v[i]) for k, v in res.items()}})
                    if (label, method) not in order:
                        order.append((label, method))
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out = args.out or ROOT / f'checkpoints/books_truth/eval_test{len(users)}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 40)
    cols = ['NDCG@20 все', 'Recall@50 все', 'HR@50 все', 'NDCG@20 тёплые', 'Recall@50 тёплые', 'NDCG@20 новые',
            'Recall@50 новые', 'новых в top-50, %']
    tab = df.groupby(['модель', 'способ'], sort=False)[cols].mean().reindex(pd.MultiIndex.from_tuples(order))
    print(f'\n=== test, первые {len(users):,} пользователей: средние по пользователям')
    print(tab.round(4).to_string())

    ref = order[0] if args.ref == 0 else next(o for o in order if o[0].startswith(load_label(args.models[args.ref])))
    pu = df.set_index(['модель', 'способ', 'польз.'])
    rng = np.random.default_rng(0)
    res = []
    for key in order:
        if key == ref:
            continue
        row = {'модель': key[0], 'способ': key[1]}
        for c in ('NDCG@20 все', 'Recall@50 все', 'NDCG@20 тёплые', 'NDCG@20 новые'):
            d = (pu.loc[key, c] - pu.loc[ref, c]).dropna().to_numpy()
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(args.boot)])
            row[c] = f'{d.mean():+.4f} [{np.quantile(bs, 0.025):+.4f}; {np.quantile(bs, 0.975):+.4f}]'
        res.append(row)
    if res:
        print(f'\n=== Разность с {ref[0]} / {ref[1]}: среднее и 95 % бутстреп-интервал по пользователям')
        print(pd.DataFrame(res).set_index(['модель', 'способ']).to_string())
    print(f'→ {out}')


def load_label(spec_str: str) -> str:
    """Начало подписи модели (run_name) по 'конфиг[:чекпойнт]' — для выбора --ref."""
    _, cfg = load_model_config(ROOT / spec_str.partition(':')[0])
    return cfg.output.run_name


if __name__ == '__main__':
    main()
