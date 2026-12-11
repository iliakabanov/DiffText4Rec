"""
Books val: попадает ли один вектор (MSE, CE) «между» кластерами интересов пользователя в чужие кластеры, и как это
зависит от размерности пространства.

Допущение: пользователь хочет кластеры своих ответов C_u с весами π_c (доля ответов), внутри кластера ему всё
равно: w_i = π_c / |c|. Кластеры — сферический k-means в полном центрированном пространстве Qwen (1024),
k = 50 / 500 / 2000 (размер «множества безразличия»); состав кластеров одинаков при всех d.
Выдача — в S_d: Qwen → нормировка → центрирование → первые d главных компонент → нормировка; top-50 по косинусу.
μ_c — среднее книг кластера в S_d.

Запросы:
  MSE (между центрами, веса π) — v = Σ π_c μ_c (= Σ w_i e_i, оптимум MSE);
  середина, равные веса     — v = Σ норм(μ_c);
  CE                         — v = argmax Σ w_i log softmax⟨v, e_i⟩, норма свободна (Adam);
  CE, норма 20               — то же при |v| = 20 (как cos/τ при τ = 0,05 у нашего SASRec);
  отдельные центры           — запрос на каждый норм(μ_c), мест в top-50 пропорционально π_c, без повторов;
  отдельные CE               — то же, но запрос кластера — CE-оптимум при w, равномерном по этому кластеру
                               (центр сам по себе нечист: его top-50 вылезает из ячейки k-means);
  один сэмпл                 — книга i ~ w, её 50 ближайших соседей; среднее по --samples сэмплам.
Чистота — доля top-50 из кластеров C_u, делённая на максимально возможную min(1, Σ|c| / 50).
Эффект «между»: MSE — отдельные центры − MSE; CE — отдельные CE − CE (контроль страдает только от размытия).

Группы: пользователи с ответами в ≥ 2 кластерах; с одним кластером (контроль размытия: усреднять нечего);
случайные кластеры — у каждого пользователя первой группы кластеры заменены случайными (по частоте кластеров
среди ответов val) с теми же весами.

    python scripts/val_between_purity.py [--ks 50 500 2000] [--dims ...] [--users 1000]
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
K_TOP = 50


def kmeans(X: torch.Tensor, C: int, it: int = 50, seed: int = 0) -> np.ndarray:
    """Сферический k-means (как для books_kmeans_c50/c500): случайные центры, 50 итераций."""
    gen = torch.Generator(device=X.device).manual_seed(seed)
    cen = X[torch.randperm(len(X), generator=gen, device=X.device)[:C]].clone()
    for _ in range(it):
        lab = (X @ cen.T).argmax(1)
        cen = F.normalize(torch.zeros_like(cen).index_add_(0, lab, X) + 1e-9, dim=1)
    return (X @ cen.T).argmax(1).cpu().numpy()


def labels(k: int, Xfull: torch.Tensor) -> np.ndarray:
    path = ROOT / f'checkpoints/books_kmeans_c{k}.npy'
    if not path.exists():
        print(f'k-means k={k} → {path}', flush=True)
        np.save(path, kmeans(Xfull, k))
    return np.load(path)


def interests(val: pd.DataFrame, lab: np.ndarray, k: int, n_users: int, rng) -> dict[str, list]:
    """Группа → список (кластеры, веса π)."""
    multi, single = [], []
    for t in val['targets']:
        cl, cnt = np.unique(lab[np.asarray(t)], return_counts=True)
        (multi if len(cl) >= 2 else single).append((cl, cnt / cnt.sum()))
    marg = np.bincount(np.concatenate([lab[np.asarray(t)] for t in val['targets']]), minlength=k).astype(float)
    marg /= marg.sum()
    pick = lambda L: [L[i] for i in rng.choice(len(L), min(n_users, len(L)), replace=False)]
    multi, single = pick(multi), pick(single)
    rnd = [(rng.choice(k, len(cl), replace=False, p=marg), pi) for cl, pi in multi]
    return {'≥ 2 кластера': multi, '1 кластер (контроль)': single, 'случайные кластеры': rnd}


def quotas(p: np.ndarray, caps: np.ndarray, total: int = K_TOP) -> np.ndarray:
    """Места пропорционально весам, но не больше размера кластера: излишек делится между остальными
    пропорционально весам; дробные остатки — по наибольшему остатку."""
    total = int(min(total, caps.sum()))
    exact = np.zeros(len(p))
    free = np.ones(len(p), dtype=bool)
    left = float(total)
    while True:
        exact[free] = p[free] / p[free].sum() * left
        over = free & (exact > caps)
        if not over.any():
            break
        exact[over] = caps[over]
        free &= ~over
        left = total - exact[~free].sum()
    q = np.floor(exact + 1e-9).astype(int)
    room = np.argsort(-(exact - q), kind='stable')
    room = room[q[room] < caps[room]]
    q[room[:total - q.sum()]] += 1
    return q


def fit_ce(X: torch.Tensor, W: torch.Tensor, v0: torch.Tensor, norm: float | None, steps: int, lr: float) -> torch.Tensor:
    """argmax Σ w_i log softmax⟨v, e_i⟩; norm=None — свободная норма, иначе |v| = norm."""
    u = (v0 * (1.0 if norm else 5.0)).clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    for _ in range(steps):
        v = norm * F.normalize(u, dim=1) if norm else u
        loss = -(W * (v @ X.T).log_softmax(1)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return norm * F.normalize(u, dim=1) if norm else u


def merge(ub: list, ctop: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """По списку top-50 на кластер: квоты ∝ π (не больше размера кластера), слияние без повторов (кластер с
    большей квотой выбирает первым), недобор — по кругу из тех же списков."""
    merged = np.empty((len(ub), K_TOP), dtype=np.int64)
    for i, (cl, pi) in enumerate(ub):
        q = quotas(np.asarray(pi, dtype=float), sizes[np.asarray(cl)])
        taken, chosen = set(), []
        for j in np.argsort(-q, kind='stable'):
            got = 0
            for it in ctop[cl[j]]:
                if got == q[j]:
                    break
                if it not in taken:
                    taken.add(it); chosen.append(it); got += 1
        for it in ctop[np.asarray(cl)].T.ravel():
            if len(chosen) == K_TOP:
                break
            if it not in taken:
                taken.add(it); chosen.append(it)
        merged[i] = chosen
    return merged


def cluster_tops(X: torch.Tensor, labt: torch.Tensor, k: int, used: np.ndarray, args, dev):
    """μ_c, норм. центры, top-50 центра и top-50 CE-оптимума кластера (w равномерно по кластеру; только used)."""
    d = X.shape[1]
    sizes = torch.bincount(labt, minlength=k).float()
    mu = torch.zeros(k, d, device=dev).index_add_(0, labt, X) / sizes.clamp(min=1)[:, None]
    cn = F.normalize(mu, dim=1)
    ctop = torch.cat([(cn[s:s + 512] @ X.T).topk(K_TOP, 1).indices for s in range(0, k, 512)]).cpu().numpy()
    cetop = np.full((k, K_TOP), -1, dtype=np.int64)
    for s in range(0, len(used), args.bs):
        cb = torch.as_tensor(used[s:s + args.bs], device=dev)
        W = (labt[None, :] == cb[:, None]).float()
        W /= W.sum(1, keepdim=True)
        v = fit_ce(X, W, cn[cb], None, args.steps, args.lr)
        cetop[used[s:s + args.bs]] = (v @ X.T).topk(K_TOP, 1).indices.cpu().numpy()
    return sizes, mu, cn, ctop, cetop


def run(X: torch.Tensor, labt: torch.Tensor, k: int, users: list, tops, args, dev) -> dict[str, float]:
    sizes, mu, cn, ctop, cetop = tops
    out = {q: [] for q in ('MSE (между центрами)', 'середина, равные веса', 'CE', 'CE, норма 20',
                           'отдельные центры', 'отдельные CE', 'один сэмпл')}
    for s in range(0, len(users), args.bs):
        ub = users[s:s + args.bs]
        B = len(ub)
        Pk = torch.zeros(B, k, device=dev)
        for i, (cl, pi) in enumerate(ub):
            Pk[i, torch.as_tensor(cl, device=dev)] = torch.as_tensor(pi, dtype=torch.float32, device=dev)
        Cm = Pk > 0
        maxp = ((Cm.float() @ sizes) / K_TOP).clamp(max=1)
        pur = lambda top: Cm.gather(1, labt[top]).float().mean(1) / maxp
        W = (Pk / sizes.clamp(min=1))[:, labt]                                     # (B, N), строки в сумме 1
        v_mse = Pk @ mu
        res = {'MSE (между центрами)': pur((v_mse @ X.T).topk(K_TOP, 1).indices),
               'середина, равные веса': pur((Cm.float() @ cn @ X.T).topk(K_TOP, 1).indices)}
        v0 = F.normalize(v_mse, dim=1)
        res['CE'] = pur((fit_ce(X, W, v0, None, args.steps, args.lr) @ X.T).topk(K_TOP, 1).indices)
        res['CE, норма 20'] = pur((fit_ce(X, W, v0, 20.0, args.steps, args.lr) @ X.T).topk(K_TOP, 1).indices)
        sz = sizes.long().cpu().numpy()
        res['отдельные центры'] = pur(torch.as_tensor(merge(ub, ctop, sz), device=dev))
        res['отдельные CE'] = pur(torch.as_tensor(merge(ub, cetop, sz), device=dev))
        smp = torch.multinomial(W, args.samples, replacement=True)                 # (B, S)
        top = (X[smp.reshape(-1)] @ X.T).topk(K_TOP, 1).indices.view(B, args.samples, K_TOP)
        res['один сэмпл'] = torch.stack([pur(top[:, j]) for j in range(args.samples)], 1).mean(1)
        for q, v in res.items():
            out[q].append(v)
    return {q: torch.cat(v).mean().item() * 100 for q, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ks', type=int, nargs='+', default=[50, 500, 2000])
    ap.add_argument('--dims', type=int, nargs='+', default=[1024, 512, 256, 128, 64, 32, 16, 8])
    ap.add_argument('--users', type=int, default=1000, help='пользователей на группу')
    ap.add_argument('--samples', type=int, default=10)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(ROOT / 'checkpoints/books_between_purity.csv'))
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                     dtype=torch.float32, device=dev)
    Xfull = F.normalize(E - E.mean(0), dim=1)                                      # пространство k-means
    X0 = F.normalize(E, dim=1)
    X0 = X0 - X0.mean(0)
    _, _, Vh = torch.linalg.svd(X0, full_matrices=False)

    rows = []
    for k in args.ks:
        lab = labels(k, Xfull)
        labt = torch.as_tensor(lab, device=dev)
        groups = interests(val, lab, k, args.users, np.random.default_rng(args.seed))
        used = np.unique(np.concatenate([np.concatenate([c for c, _ in us]) for us in groups.values()]))
        for d in args.dims:
            X = F.normalize(X0 @ Vh[:d].T, dim=1)
            tops = cluster_tops(X, labt, k, used, args, dev)
            for g, users in groups.items():
                r = run(X, labt, k, users, tops, args, dev)
                rows.append({'k': k, 'd': d, 'группа': g, 'польз.': len(users), **r})
                print(f'k={k} d={d} {g}: ' + ', '.join(f'{q} {v:.1f}' for q, v in r.items()), flush=True)
    df = pd.DataFrame(rows)
    df['эффект MSE, п.п.'] = df['отдельные центры'] - df['MSE (между центрами)']
    df['эффект CE, п.п.'] = df['отдельные CE'] - df['CE']
    df.to_csv(args.out, index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    for (k, g), sub in df.groupby(['k', 'группа'], sort=False):
        print(f'\n=== k={k}, {g} ({sub["польз."].iloc[0]} польз.), чистота top-50, %')
        print(sub.drop(columns=['k', 'группа', 'польз.']).round(1).to_string(index=False))


if __name__ == '__main__':
    main()
