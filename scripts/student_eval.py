"""
Оценка учеников (scripts/student_configs.py, src/models/distill.py) на первых --users пользователях test
(scripts/truth_split.py) — тех же, что в опытах с истинами.

По реальным ответам (выдача по всему каталогу, как при обучении):
  Recall@50 и NDCG@20 — по всем ответам, только по тёплым и только по новым (пользователи без таких ответов в
  соответствующее среднее не входят); доля новых книг в первых 20 и 50 выдачи.
Диагностики:
  R / V* под учителем (основной ансамбль, checkpoints/books_truth/teacher_p.npz, τ из калибровки):
      «тёплые» — выдача только среди тёплых (сравнимо с таблицей: обученный SASRec 28 %, v_CE 79 %, R_max 100 %);
      «весь каталог» — выдача как есть (новые книги в первых 50 дают ноль);
  доли закрытых разрывов (по средним): (R − R_A) / (R_vCE − R_A) и (R − R_vCE) / (R_max − R_vCE), R_vCE и R_max —
      из checkpoints/books_truth/best_vector_teacher_test<N>.csv (d = 1024, M = весь);
  косинус вектора ученика с v_CE и с «CE по top-50 p_T» того же пользователя — оба ищутся здесь, в пространстве
      ученика (его таблица товаров), softmax по тёплым (как у ученика при обучении);
  R / V* под «соседями» (k = 50, r = 5, полный каталог; scripts/truths.py) — проверка, не связанная с учителем.
Модели одной группы (имя без _s<сид>) усредняются по сидам; доверительные интервалы разности с A — бутстреп по
пользователям (--boot повторов) для усреднённой по сидам метрики пользователя.

Выход: checkpoints/books_truth/student_eval_test<N>.csv (по пользователям и моделям) и сводка в stdout.

    python scripts/student_eval.py                     # все configs/books_truth/student_*.yaml с best.pt
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from builders import load_model_config                     # noqa: E402
from evaluate import set_metrics                           # noqa: E402
from teacher_calibrate import batches, load_teacher_p      # noqa: E402
from truth_tables import Setup                             # noqa: E402
from truths import Truth, test_users, warm_items           # noqa: E402
from val_between_purity import fit_ce                      # noqa: E402

F = torch.nn.functional
REF = 'configs/books_temporal/sasrec_text_std_cosine.yaml:latest.pt'


def load_student(config: str, ckpt: str, dev):
    """Ученик без учителей (они нужны только для обучающих целей) и без стартового чекпойнта."""
    spec, cfg = load_model_config(ROOT / config)
    if hasattr(cfg.model, 'variant'):
        cfg.model.variant, cfg.model.init_checkpoint = 'A', None
    model = spec.build(cfg).to(dev)
    st = torch.load(Path(cfg.output.dir) / cfg.output.run_name / ckpt, map_location=dev)
    model.load_state_dict(st['model_state'])
    return model.eval(), cfg, st.get('epoch', '?')


def per_user(top: torch.Tensor, targets: torch.Tensor, k: int) -> dict:
    """top (B, ≥k), targets (B, T) с −1 → Recall@k и NDCG@k по пользователям (NaN без ответов)."""
    hits = (top[:, :k, None] == targets[:, None, :]).any(-1).float()            # (B, k)
    n = (targets >= 0).sum(1)
    disc = 1.0 / torch.log2(torch.arange(k, device=top.device, dtype=torch.float) + 2)
    ideal = disc.cumsum(0)[(n.clamp(min=1, max=k) - 1)]
    rec = hits.sum(1) / n.clamp(min=1)
    ndcg = (hits * disc).sum(1) / ideal
    nan = torch.full_like(rec, float('nan'))
    return {'Recall': torch.where(n > 0, rec, nan), 'NDCG': torch.where(n > 0, ndcg, nan)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='*', help='конфиги учеников (по умолчанию все configs/books_truth/student_*.yaml)')
    ap.add_argument('--ckpt', default='best.pt')
    ap.add_argument('--ref', default=REF, help='прежний текстовый SASRec (исходная точка «28 %»); none — без него')
    ap.add_argument('--users', type=int, default=5000)
    ap.add_argument('--teacher-p', type=Path, default=ROOT / 'checkpoints/books_truth/teacher_p.npz')
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--steps', type=int, default=300, help='шагов Adam для v_CE')
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.chdir(ROOT)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    configs = args.models or sorted(str(p.relative_to(ROOT)).replace('\\', '/')
                                    for p in (ROOT / 'configs/books_truth').glob('student_*.yaml'))
    users = test_users(args.users)
    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df').iloc[users].reset_index(drop=True)
    warm_ids = torch.as_tensor(warm_items(), device=dev)
    N = 55926
    warm = torch.zeros(N, dtype=torch.bool, device=dev)
    warm[warm_ids] = True
    for col, keep in (('warm', lambda t: warm[t].item()), ('new', lambda t: not warm[t].item())):
        val[f'targets_{col}'] = [[t for t in ts if keep(t)] for ts in val['targets']]

    tz = np.load(args.teacher_p)
    assert np.array_equal(tz['users'][:len(users)], users), 'логиты учителя посчитаны не для тех пользователей test'
    p_T = load_teacher_p(args.teacher_p, None, dev)[1][:len(users)]                  # (U, N), нули на новых
    print(f'Учитель: τ = {float(tz["tau"]):.3f}; пользователей {len(users):,}', flush=True)
    ns = argparse.Namespace(truth='knn', rs=[5], ks=[50], sim_k=500, interest_k=200, dims=[], sasrec=[], cosmos=[],
                            seed=0)
    S = Setup(ns, users)
    knn = Truth(ns, S, users, None)

    bv_path = ROOT / f'checkpoints/books_truth/best_vector_teacher_test{len(users)}.csv'
    bv = None
    if bv_path.exists():
        bv = pd.read_csv(bv_path)
        bv = bv[(bv['M'] == 'весь') & (bv['d'] == 1024)]
        bv = bv if len(bv) else None
    if bv is None:
        print(f'нет {bv_path.name} с d = 1024: доли закрытых разрывов не считаются', flush=True)

    models = [(c, args.ckpt) for c in configs]
    if args.ref and args.ref != 'none':
        c, _, k = args.ref.partition(':')
        models.append((c, k or 'latest.pt'))
    rows = []
    for config, ckpt in models:
        model, cfg, ep = load_student(config, ckpt, dev)
        name = cfg.output.run_name
        print(f'{name} (эпоха {ep})', flush=True)
        table = model._item_table().float()
        is_student = type(model).__name__ == 'SASRecDistill'
        metric = getattr(model, 'retrieval_metric', 'dot')
        tw = table[warm_ids]
        with torch.no_grad():
            for s, b in enumerate(batches(val, cfg.data.max_seq_len, cfg.data.padding_idx, args.bs, None, dev)):
                sl = np.arange(s * args.bs, min((s + 1) * args.bs, len(users)))
                h = model(b['history'], b['mask']).float()
                q = F.normalize(h, dim=-1) if metric == 'cosine' else h
                tab = F.normalize(table, dim=-1) if metric == 'cosine' else table
                sc = q @ tab.T                                                       # (B, N)
                top = sc.topk(50, 1).indices
                top_w = sc.masked_fill(~warm, float('-inf')).topk(50, 1).indices
                res = {}
                for col in ('targets', 'targets_warm', 'targets_new'):
                    T = val[col].iloc[sl].tolist()
                    tg = torch.full((len(sl), max(1, max(map(len, T)))), -1, dtype=torch.long, device=dev)
                    for i, t in enumerate(T):
                        tg[i, :len(t)] = torch.as_tensor(t, device=dev)
                    sub = col.replace('targets', 'все').replace('все_', '')
                    res[f'Recall@50 {sub}'] = per_user(top, tg, 50)['Recall']
                    res[f'NDCG@20 {sub}'] = per_user(top, tg, 20)['NDCG']
                res['новых в top-20, %'] = (~warm[top[:, :20]]).float().mean(1) * 100
                res['новых в top-50, %'] = (~warm[top]).float().mean(1) * 100
                P = p_T[sl]
                vstar = P.topk(50, 1).values.sum(1)
                res['R/V* учитель, тёплые'] = P.gather(1, top_w).sum(1) / vstar * 100
                res['R/V* учитель, весь каталог'] = P.gather(1, top).sum(1) / vstar * 100
                Wk = knn.p(sl, {'k': 50, 'r': 5})
                res['R/V* соседи'] = Wk.gather(1, top).sum(1) / Wk.topk(50, 1).values.sum(1) * 100
                if is_student:                                                    # v_CE и «CE по top-50» в его пространстве
                    with torch.enable_grad():
                        Pw = P[:, warm_ids]
                        v_ce = fit_ce(tw, Pw, F.normalize(Pw @ tw, dim=1), None, args.steps, 0.1)
                        P50 = torch.zeros_like(Pw).scatter_(1, Pw.topk(50, 1).indices, Pw.topk(50, 1).values)
                        P50 = P50 / P50.sum(1, keepdim=True)
                        v_50 = fit_ce(tw, P50, F.normalize(P50 @ tw, dim=1), None, args.steps, 0.1)
                    res['cos с v_CE'] = F.cosine_similarity(h, v_ce, dim=1)
                    res['cos с CE top-50'] = F.cosine_similarity(h, v_50, dim=1)
                for i, u in enumerate(users[sl]):
                    rows.append({'модель': name, 'польз.': int(u), **{k: float(v[i]) for k, v in res.items()}})
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out = args.out or ROOT / f'checkpoints/books_truth/student_eval_test{len(users)}.csv'
    df.to_csv(out, index=False)
    report(df, bv, args.boot)
    print(f'→ {out}')


def group(name: str) -> str:
    return re.sub(r'_s\d+$', '', name)


def report(df: pd.DataFrame, bv: pd.DataFrame, boot: int) -> None:
    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 40)
    df = df.copy()
    df['группа'] = df['модель'].map(group)
    cols = [c for c in df.columns if c not in ('модель', 'польз.', 'группа')]
    seeds = df.groupby('группа')['модель'].nunique()
    pu = df.groupby(['группа', 'польз.'])[cols].mean()                              # по сидам → по пользователю
    tab = pu.groupby('группа').mean()
    tab.insert(0, 'сидов', seeds)
    print('\n=== Средние по пользователям test (усреднены по сидам)')
    main_cols = ['сидов', 'NDCG@20 все', 'Recall@50 все', 'NDCG@20 warm', 'Recall@50 warm', 'NDCG@20 new',
                 'Recall@50 new', 'новых в top-50, %', 'R/V* учитель, тёплые', 'R/V* учитель, весь каталог',
                 'R/V* соседи', 'cos с v_CE', 'cos с CE top-50']
    print(tab[[c for c in main_cols if c in tab]].round(4).to_string())

    a = [g for g in tab.index if g.startswith('student_A')]
    if a and bv is not None:
        r_a = tab.loc[a[0], 'R/V* учитель, тёплые']
        r_ce = (bv['R(v_CE)'] / bv['V*']).mean() * 100
        r_max = (bv[['R_max', 'R лучшего кандидата']].max(axis=1) / bv['V*']).mean() * 100
        print(f'\nПод учителем (выдача среди тёплых): A {r_a:.1f}, v_CE {r_ce:.1f}, R_max {r_max:.1f} % от V*')
        gaps = pd.DataFrame({'R/V*': tab['R/V* учитель, тёплые'],
                             'закрыто A → v_CE': (tab['R/V* учитель, тёплые'] - r_a) / (r_ce - r_a),
                             'закрыто v_CE → R_max': (tab['R/V* учитель, тёплые'] - r_ce) / (r_max - r_ce)})
        print(gaps.round(3).to_string())
    if a:
        a = a[0]
        print(f'\n=== Разность с {a}: среднее и 95 % бутстреп-интервал по пользователям ({boot} повторов)')
        rng = np.random.default_rng(0)
        out = []
        for g in tab.index:
            if g == a:
                continue
            row = {'группа': g}
            for c in ('NDCG@20 все', 'Recall@50 все', 'NDCG@20 warm', 'NDCG@20 new'):
                d = (pu.loc[g, c] - pu.loc[a, c]).dropna().to_numpy()
                bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(boot)])
                row[c] = f'{d.mean():+.4f} [{np.quantile(bs, 0.025):+.4f}; {np.quantile(bs, 0.975):+.4f}]'
            out.append(row)
        print(pd.DataFrame(out).set_index('группа').to_string())


if __name__ == '__main__':
    main()
