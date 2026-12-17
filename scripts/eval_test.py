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
                      по каждой из --metrics;
    «шаг из шума»   — то же из x ~ N(0, I) (стартовый шум сэмплинга); по умолчанию не считается.
  У DiffuRec (models/diffurec.py) «шаг из нуля» — его режим one_step_zero; «шага из шума» нет; ещё «без шума» —
  режим no_noise (x_T = 0, цепочка из средних без шума), только по --modes.
Выдача по частотам (--freq ПОДПИСЬ=npz[:округление]) — 50 книг с наибольшим счётчиком из готовой оценки распределения
scripts/books_diffusion_p.py (M сэмплов на пользователя, округление к ближайшей книге), только у пользователей npz.
Бейзлайны (--baselines): популярность — число взаимодействий книги до отсечки; соседи — 50 ближайших пользователей val
по истории (мешок кластеров k-means c500, TF-IDF, косинус, без самого себя), их последние 5 книг до отсечки (без
утечки: всё до отсечки). Ничьи везде разбиваются случайно (номер товара упорядочен по популярности — была бы утечка).
Сэмплинг — с сидом train.EVAL_SEED. Модели вида ученика (sasrec_distill) собираются без учителей.
Разность с --ref (номер в --models; без --models — с первой строкой) — среднее и 95 % бутстреп-интервал по пользователям.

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
def one_step(model, history: torch.LongTensor, mask: torch.FloatTensor, noise: bool = False,
             n: int = 1) -> torch.Tensor:
    """x̂_0 денойзера на самом шумном шаге t = T − 1 (первый шаг сэмплинга; шаг T модель не видела): (B · n, d),
    строки b·n … b·n + n − 1 — пользователя b. Старт x = 0 или, при noise, x ~ N(0, I) — тот же стартовый шум, что
    у сэмплинга (denoiser.noise_like). У DDPM τ = 1 − t/T (processes.DDPM.tau), так что это τ = 1/T, а не 1."""
    ctx = model.denoiser.cached(sample_context(model.encode_history(history, mask), n))
    x = model.denoiser.noise_like(ctx) if noise else \
        torch.zeros(int(ctx.rows.sum()), model.denoiser.d, device=history.device)
    tau = model.process.tau(torch.full((x.shape[0],), model.process.T - 1, device=history.device))
    return model.denoiser.guided(x, ctx, tau, 0.0)


@torch.no_grad()
def diffurec_mode(model, history: torch.LongTensor, mode: str) -> torch.Tensor:
    """DiffuRec (models/diffurec.py): x_0 в режиме reverse_p_sample оригинала — one_step_zero (x = 0, один вызов на
    t = T − 1) или no_noise (x_T = 0, цепочка из средних без шума). (B, d)."""
    old, model.sampling_mode = model.sampling_mode, mode
    try:
        return model._reverse(history)
    finally:
        model.sampling_mode = old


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
    ap.add_argument('--models', nargs='*', default=[], help='конфиг[:чекпойнт], чекпойнт по умолчанию best.pt')
    ap.add_argument('--freq', nargs='*', default=[],
                    help='ПОДПИСЬ=путь.npz[:округление] — выдача по частотам из scripts/books_diffusion_p.py '
                         '(округление по умолчанию l2); только у пользователей npz')
    ap.add_argument('--baselines', nargs='*', default=[], choices=['pop', 'knn', 'last', 'mean'],
                    help='pop — популярность до отсечки; knn — 50 ближайших пользователей val по истории (мешок '
                         'кластеров k-means c500, TF-IDF), их последние 5 книг до отсечки; last / mean — вектор '
                         'последней книги истории / средний вектор истории (последние 49, как у моделей) в S_1024, '
                         '50 ближайших по скалярному произведению')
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

    def score(label: str, method: str, uid, top: torch.Tensor, tg: torch.Tensor) -> None:
        """Метрики выдачи top (B, 50) против ответов tg (B, T) → строки по пользователям."""
        res = {'новых в top-50, %': (~warm[top]).float().mean(1) * 100}
        for part, t in (('все', tg), ('тёплые', torch.where((tg >= 0) & warm[tg.clamp(min=0)], tg, -1)),
                        ('новые', torch.where((tg >= 0) & ~warm[tg.clamp(min=0)], tg, -1))):
            res.update({f'{k} {part}': v for k, v in metrics(top, t).items()})
        for i, u in enumerate(uid):
            rows.append({'модель': label, 'способ': method, 'польз.': int(u), **{k: float(v[i]) for k, v in res.items()}})
        if (label, method) not in order:
            order.append((label, method))

    gen = torch.Generator(device=dev).manual_seed(0)
    tie = lambda shape: torch.rand(shape, generator=gen, device=dev) * 1e-3     # ничьи — случайно, не по номеру товара

    if args.baselines:                                                           # бейзлайны без обучения
        train = pd.read_pickle(ROOT / 'data/processed/books_temporal/train_data.df')
        cnt = np.zeros(55926)
        for seq, n in zip(train['seq'], train['len_seq']):
            np.add.at(cnt, np.asarray(seq, dtype=np.int64)[-n:], 1)
        np.add.at(cnt, train['next'].to_numpy(dtype=np.int64), 1)
        pop = torch.as_tensor(cnt, dtype=torch.float32, device=dev)
        allval = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
        if 'knn' in args.baselines:
            from val_ce_vs_sample_knn import history_vectors
            Hv = torch.as_tensor(history_vectors(list(allval['seq']), np.load(ROOT / 'checkpoints/books_kmeans_c500.npy'),
                                                 500), device=dev)
            last5 = [np.asarray(s)[-5:] for s in allval['seq']]
        if {'last', 'mean'} & set(args.baselines):                               # S_1024: центрирование + норма 1
            E = torch.tensor(np.asarray(pd.read_pickle(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle')),
                             dtype=torch.float32, device=dev)
            S = torch.nn.functional.normalize(E - E.mean(0), dim=1)
            S = torch.cat([S, torch.zeros(1, S.shape[1], device=dev)])         # паддинг 55926 → нулевой вектор
        for s, b in enumerate(batches(val, 49, 55926, args.bs, 'targets', dev)):
            uid = users[s * args.bs: s * args.bs + len(b['history'])]
            tg = b['targets']
            if 'last' in args.baselines:                                         # паддинг слева → последняя позиция
                score('последняя книга истории', 'S_1024, dot', uid,
                      (S[b['history'][:, -1]] @ S[:-1].T).topk(50, 1).indices, tg)
            if 'mean' in args.baselines:
                v = (S[b['history']] * b['mask'][..., None]).sum(1) / b['mask'].sum(1, keepdim=True)
                score('средний вектор истории', 'S_1024, dot', uid,
                      (v @ S[:-1].T).topk(50, 1).indices, tg)
            if 'pop' in args.baselines:
                score('популярность', 'до отсечки', uid, (pop + tie((len(uid), 55926))).topk(50, 1).indices, tg)
            if 'knn' in args.baselines:
                ut = torch.as_tensor(uid, device=dev)
                sim = Hv[ut] @ Hv.T
                sim[torch.arange(len(ut), device=dev), ut] = -2                     # без самого себя
                nb = sim.topk(50, 1).indices.cpu().numpy()
                sc = tie((len(uid), 55926))
                for i, row in enumerate(nb):
                    it = torch.as_tensor(np.concatenate([last5[j] for j in row]), device=dev)
                    sc[i].index_add_(0, it, torch.full((len(it),), 1.0 / 50, device=dev))
                score('соседи (до отсечки)', 'k = 50, последние 5 книг', uid, sc.topk(50, 1).indices, tg)

    for spec in args.freq:                                                       # выдача по частотам из npz
        label, _, rest = spec.partition('=')
        head, _, tail = rest.rpartition(':')
        known = {'l2', 'dot', 'cosine', 'l2@warm', 'dot@warm', 'cosine@warm'}
        path, rnd = (head, tail) if head and tail in known else (rest, 'l2')    # путь может содержать «C:»
        z = np.load(path)
        where = {int(u): j for j, u in enumerate(z['users'])}
        ptr, item, count = z[f'{rnd}_ptr'], z[f'{rnd}_item'], z[f'{rnd}_count']
        print(f'{label}: частоты из {path}, пользователей {len(where):,}, M = {int(z["M"]):,}, округление {rnd}', flush=True)
        for s, b in enumerate(batches(val, 49, 55926, args.bs, 'targets', dev)):
            uid = users[s * args.bs: s * args.bs + len(b['history'])]
            have = [i for i, u in enumerate(uid) if int(u) in where]
            if not have:
                continue
            sc = tie((len(have), 55926))
            for r, i in enumerate(have):
                j = where[int(uid[i])]
                sc[r, torch.as_tensor(item[ptr[j]:ptr[j + 1]].astype(np.int64), device=dev)] += \
                    torch.as_tensor(count[ptr[j]:ptr[j + 1]].astype(np.float32), device=dev)
            score(label, f'частоты M = {int(z["M"]):,} ({rnd})', uid[have], sc.topk(50, 1).indices, b['targets'][have])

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
                    for mode, noise in (('шаг из нуля', False), ('шаг из шума', True)):
                        if mode not in args.modes:
                            continue
                        if hasattr(model, 'sampling_mode'):                     # DiffuRec: свой режим одного шага
                            if noise:
                                continue                                         # шага из шума у него нет
                            z = diffurec_mode(model, h, 'one_step_zero').float()
                        else:
                            z = one_step(model, h, m, noise).float()
                        for met in args.metrics:
                            tops[f'{mode} ({met})'] = retrieve(z, items, met, 50)
                    if 'без шума' in args.modes and hasattr(model, 'sampling_mode'):
                        z = diffurec_mode(model, h, 'no_noise').float()
                        for met in args.metrics:
                            tops[f'без шума ({met})'] = retrieve(z, items, met, 50)
                for method, top in tops.items():
                    score(label, method, uid, top, tg)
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

    ref = next(o for o in order if o[0].startswith(load_label(args.models[args.ref]))) if args.models else order[0]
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
