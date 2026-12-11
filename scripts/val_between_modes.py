"""
Books val, проверка A: вырезается ли объединение узких мод пользователя одной шапкой (одним линейным запросом)
в пространстве размерности d.

Пространство S_d: Qwen → нормировка → центрирование → первые d главных компонент → нормировка; выдача по
косинусу, т. е. top-K линейного запроса v — шапка сферы вокруг v.
Мода ответа t — его r ближайших соседей по косинусу в том же S_d (по построению шапка: вектор на моду накрывает её
на 100 %). U — объединение мод пользователя, K = |U|.
Покрытие одним вектором Cov₁ = max_v |top-K(v) ∩ U| / K, потеря L = 1 − Cov₁ — доля мест, которые неизбежно
занимают чужие товары («товары между модами»). max по v ищется приближённо: кандидаты — норм. среднее U,
норм. сумма ответов, softmax-CE по U и nce (каждый товар U против всех чужих: −log σ(s_i − lse_чужих)); Adam,
лучшая точка по ходу; берётся лучший кандидат. Значит Cov₁ — нижняя оценка, L — верхняя. Логрегрессия
«U против каталога» убрана: всегда хуже nce.

Группы (одни и те же пользователи val с |F| ≥ 2, выборка):
  одна мода (контроль)      — первый ответ, r = 50: оптимизатор обязан дать ≈ 100 % (кандидаты без самого e_t);
  реальные: все ответы       — r = ⌊50/|F|⌋;
  реальные пары (один / разные кластеры k=50) — первые два ответа, r = 25;
  случайные пары             — первый ответ пользователя и первый ответ случайного другого, r = 25;
  то же при r = 5 (узкие моды).

    python scripts/val_between_modes.py [--dims 1024 64] [--users 2000]
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
F = torch.nn.functional


def build_groups(val: pd.DataFrame, lab50: np.ndarray, n_users: int, seed: int) -> dict[str, tuple[list, list]]:
    """Группа → (списки ответов-центров мод, r на пользователя)."""
    sel = val[val['targets'].map(len) >= 2]
    rng = np.random.default_rng(seed)
    T = [np.asarray(t) for t in sel['targets'].iloc[rng.choice(len(sel), min(n_users, len(sel)), replace=False)]]
    perm = (np.arange(len(T)) + rng.integers(1, len(T), len(T))) % len(T)     # другой пользователь
    pairs = [t[:2] for t in T]
    same = np.array([lab50[p[0]] == lab50[p[1]] for p in pairs])
    rnd = [np.array([T[i][0], T[j][0]]) for i, j in enumerate(perm)]
    g = {
        'одна мода (контроль), r=50': ([t[:1] for t in T], [50] * len(T)),
        'реальные: все ответы, r=50/|F|': (T, [50 // len(t) for t in T]),
        'реальные пары, один кластер k=50, r=25': ([p for p, s in zip(pairs, same) if s], [25] * int(same.sum())),
        'реальные пары, разные кластеры k=50, r=25': ([p for p, s in zip(pairs, same) if not s], [25] * int((~same).sum())),
        'случайные пары, r=25': (rnd, [25] * len(T)),
        'реальные пары, r=5': (pairs, [5] * len(T)),
        'случайные пары, r=5': (rnd, [5] * len(T)),
    }
    return g


def coverage(S: torch.Tensor, Umask: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """|top-K(S) ∩ U| / K по строкам (K своё у каждой строки)."""
    top = S.topk(int(K.max()), 1).indices
    hit = Umask.gather(1, top).float().cumsum(1)
    return hit.gather(1, (K - 1)[:, None]).squeeze(1) / K


def fit(X: torch.Tensor, Umask: torch.Tensor, K: torch.Tensor, v0: torch.Tensor, kind: str,
        steps: int, lr: float, check: int = 25) -> torch.Tensor:
    """Adam по v (и порогу b для логрегрессии); возвращает лучшее покрытие по ходу обучения."""
    v = (v0 * 10).clone().requires_grad_(True)
    b = torch.zeros(len(v0), device=X.device, requires_grad=True)
    opt = torch.optim.Adam([v, b], lr=lr)
    npos = Umask.sum(1)
    nneg = Umask.shape[1] - npos
    best = torch.zeros(len(v0), device=X.device)
    for step in range(steps + 1):
        s = v @ X.T
        if step % check == 0:
            with torch.no_grad():
                best = torch.maximum(best, coverage(s, Umask, K))
        if step == steps:
            break
        if kind == 'logreg':
            z = s - b[:, None]
            loss = ((F.softplus(-z) * Umask).sum(1) / npos + (F.softplus(z) * ~Umask).sum(1) / nneg).sum()
        elif kind == 'ce':                                                       # softmax-CE по U
            loss = -((s.log_softmax(1) * Umask).sum(1) / npos).sum()
        else:                                     # nce: каждый товар U против всех чужих, −log σ(s_i − lse_чужих)
            lse_neg = s.masked_fill(Umask, float('-inf')).logsumexp(1, keepdim=True)
            loss = ((F.softplus(lse_neg - s) * Umask).sum(1) / npos).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return best


def run_group(X: torch.Tensor, balls: torch.Tensor, pos: dict, targets: list, rs: list,
              steps: int, lr: float, bs: int) -> dict:
    N = X.shape[0]
    out = {c: [] for c in ('среднее U', 'сумма ответов', 'CE', 'nce', 'лучший')}
    for s in range(0, len(targets), bs):
        tb, rb = targets[s:s + bs], rs[s:s + bs]
        Umask = torch.zeros(len(tb), N, dtype=torch.bool, device=X.device)
        for i, (t, r) in enumerate(zip(tb, rb)):
            Umask[i, balls[[pos[x] for x in t], :r].reshape(-1)] = True
        K = Umask.sum(1)
        v_mean = F.normalize(Umask.float() @ X, dim=1)
        v_sum = F.normalize(torch.stack([X[torch.as_tensor(t, device=X.device)].sum(0) for t in tb]), dim=1)
        c = {'среднее U': coverage(v_mean @ X.T, Umask, K),
             'сумма ответов': coverage(v_sum @ X.T, Umask, K),
             'CE': fit(X, Umask, K, v_mean, 'ce', steps, lr),
             'nce': fit(X, Umask, K, v_mean, 'nce', steps, lr)}
        c['лучший'] = torch.stack(list(c.values())).max(0).values
        for k, v in c.items():
            out[k].append(v)
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dims', type=int, nargs='+', default=[1024, 512, 256, 128, 64, 32, 16, 8])
    ap.add_argument('--users', type=int, default=2000)
    ap.add_argument('--steps', type=int, default=1000)   # 1000 / 0,5: nce проходит контроль «одна мода» = 100 %
    ap.add_argument('--lr', type=float, default=0.5)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(ROOT / 'checkpoints/books_between_modes.csv'))
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    lab50 = np.load(ROOT / 'checkpoints/books_kmeans_c50.npy')
    groups = build_groups(val, lab50, args.users, args.seed)
    tid = np.unique(np.concatenate([np.concatenate(t) for t, _ in groups.values()]))
    pos = {int(x): i for i, x in enumerate(tid)}
    tid_t = torch.as_tensor(tid, device=dev)

    E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                     dtype=torch.float32, device=dev)
    X0 = F.normalize(E, dim=1)
    X0 = X0 - X0.mean(0)
    _, _, Vh = torch.linalg.svd(X0, full_matrices=False)

    rows = []
    for d in args.dims:
        X = F.normalize(X0 @ Vh[:d].T, dim=1)
        balls = torch.cat([(X[tid_t[s:s + 1024]] @ X.T).topk(50, 1).indices for s in range(0, len(tid), 1024)])
        for name, (targets, rs) in groups.items():
            res = run_group(X, balls, pos, targets, rs, args.steps, args.lr, args.bs)
            L = 1 - res['лучший']
            row = {'d': d, 'группа': name, 'польз.': len(targets),
                   **{f'Cov₁ {k}, %': v.mean() * 100 for k, v in res.items()},
                   'L медиана, %': np.median(L) * 100, 'доля L ≥ 10 %': (L >= 0.1).mean() * 100}
            rows.append(row)
            print(f'd={d:4d} {name:45s} Cov₁ лучший {row["Cov₁ лучший, %"]:6.2f}  L медиана {row["L медиана, %"]:5.1f}  '
                  f'L≥10%: {row["доля L ≥ 10 %"]:5.1f}%   (среднее U {row["Cov₁ среднее U, %"]:.1f}, '
                  f'CE {row["Cov₁ CE, %"]:.1f}, nce {row["Cov₁ nce, %"]:.1f})', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    print(df.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
