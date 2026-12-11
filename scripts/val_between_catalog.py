"""
Books: можно ли выдать объединение двух кластеров каталога одним вектором без чужих книг, и как это зависит от
размерности пространства d и размера кластеров (k).

Кластеры — сферический k-means в полном пространстве (k = 50 / 200 / 500 / 2000; кэш checkpoints/books_kmeans_c{k}.npy);
исключены кластеры < 10 книг и мусорные (> 50 % книг с жанром unknown — без описания). Выдача — в S_d: Qwen →
нормировка → центрирование → первые d главных компонент → нормировка; косинус. Состав кластеров одинаков при всех d.

Пары (A, B): --n-uniform равномерно по кластерам каталога и --n-near соседних (B — один из 5 ближайших к A по
косинусу центров в полном пространстве). Цель — все книги A ∪ B с равным весом; выдача K = |A ∪ B| (чистота = полнота).
Запросы:
  один кластер    — CE-оптимум для A, K = |A| (сколько теряется, даже когда усреднять нечего);
  один CE         — CE-оптимум для A ∪ B;
  один MSE        — среднее A ∪ B;
  два CE          — CE-оптимумы A и B отдельно, |A| и |B| мест, без повторов (недобор — из тех же списков);
  лучший вектор   — max из CE, MSE и nce-оптимизации (каждый товар U против всех чужих), нижняя оценка потолка.
Эффект «между»: Δ = чистота(два CE) − чистота(один CE), относительный Δ / чистота(два CE); то же для MSE.
Происхождение чужих книг в выдаче одного CE: доля из кластеров «между» A и B (в S_d: ⟨m, c_C⟩ ≥ min(⟨m, c_A⟩,
⟨m, c_B⟩), m = норм(c_A + c_B)), остальное — соседи A или B по отдельности.

Нулевая модель (null): гауссово облако того же размера со спектром PCA реальных эмбеддингов, без тематических
сгустков; k-means в полном (1024) и выдача в первых d компонентах — как для реальных данных.
Для ориентира — косинус центров у реальных пар интересов (два главных кластера ответов val, ≥ 2 кластера).

Выход: --out (по паре на строку), --out без .csv + _userpairs.csv (косинусы пар пользователей), сводка в stdout.

    python scripts/val_between_catalog.py [--ks 50 200 500 2000] [--dims 1024 256 64 16] [--spaces real null]
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from val_between_modes import coverage, fit
from val_between_purity import fit_ce, kmeans, labels

ROOT = Path(__file__).resolve().parent.parent
F = torch.nn.functional


def sample_pairs(valid: np.ndarray, cen: torch.Tensor, n_uniform: int, n_near: int, rng) -> list[tuple[int, int, str]]:
    pairs = []
    for _ in range(n_uniform):
        a, b = rng.choice(valid, 2, replace=False)
        pairs.append((int(a), int(b), 'равномерные'))
    vt = torch.as_tensor(valid, device=cen.device)
    for a in rng.choice(valid, n_near):
        sim = cen[vt] @ cen[a]
        sim[vt == a] = -2
        nb = valid[sim.topk(5).indices.cpu().numpy()]
        pairs.append((int(a), int(rng.choice(nb)), 'соседние'))
    return pairs


def user_pair_cos(val: pd.DataFrame, lab: np.ndarray, cen: torch.Tensor) -> np.ndarray:
    """Косинус центров двух главных кластеров ответов у пользователей val с ответами в ≥ 2 кластерах."""
    A, B = [], []
    for t in val['targets']:
        cl, cnt = np.unique(lab[np.asarray(t)], return_counts=True)
        if len(cl) < 2:
            continue
        o = np.argsort(-cnt, kind='stable')
        A.append(cl[o[0]]); B.append(cl[o[1]])
    return (cen[torch.as_tensor(A, device=cen.device)] * cen[torch.as_tensor(B, device=cen.device)]).sum(1).cpu().numpy()


def cluster_ce_tops(X: torch.Tensor, labt: torch.Tensor, sizes: np.ndarray, used: np.ndarray, args) -> dict[int, np.ndarray]:
    """CE-оптимум каждого кластера (w равномерно по нему) → его top-L, L = 2 · max размер (запас на повторы)."""
    L = int(min(X.shape[0], 2 * sizes[used].max()))
    out = {}
    for s in range(0, len(used), args.bs):
        cb = torch.as_tensor(used[s:s + args.bs], device=X.device)
        W = (labt[None, :] == cb[:, None]).float()
        W /= W.sum(1, keepdim=True)
        v = fit_ce(X, W, F.normalize(W @ X, dim=1), None, args.steps, args.lr)
        top = (v @ X.T).topk(L, 1).indices.cpu().numpy()
        out.update({int(c): t for c, t in zip(used[s:s + args.bs], top)})
    return out


def two_lists(la: np.ndarray, lb: np.ndarray, na: int, nb: int) -> list:
    """|A| мест из списка A, |B| из списка B без повторов; недобор — по кругу из обоих списков."""
    taken, chosen = set(), []
    for lst, q in ((la, na), (lb, nb)):
        got = 0
        for it in lst:
            if got == q:
                break
            if it not in taken:
                taken.add(it); chosen.append(it); got += 1
    for it in np.stack([la, lb], 1).ravel():
        if len(chosen) == na + nb:
            break
        if it not in taken:
            taken.add(it); chosen.append(it)
    return chosen


def run_pairs(X: torch.Tensor, labt: torch.Tensor, lab: np.ndarray, sizes: np.ndarray, pairs: list, args) -> pd.DataFrame:
    dev = X.device
    k = len(sizes)
    used = np.unique([p[0] for p in pairs] + [p[1] for p in pairs])
    ctop = cluster_ce_tops(X, labt, sizes, used, args)
    cn = F.normalize(torch.zeros(k, X.shape[1], device=dev).index_add_(0, labt, X), dim=1)
    rows = []
    for s in range(0, len(pairs), args.bs):
        pb = pairs[s:s + args.bs]
        A = torch.as_tensor([p[0] for p in pb], device=dev)
        B = torch.as_tensor([p[1] for p in pb], device=dev)
        Umask = (labt[None, :] == A[:, None]) | (labt[None, :] == B[:, None])
        K = Umask.sum(1)
        W = Umask.float() / K[:, None]
        v_mse = W @ X
        v0 = F.normalize(v_mse, dim=1)
        v_ce = fit_ce(X, W, v0, None, args.steps, args.lr)
        S_ce = v_ce @ X.T
        ce = coverage(S_ce, Umask, K)
        mse = coverage(v_mse @ X.T, Umask, K)
        best = torch.maximum(ce, mse)
        if not args.no_best:
            best = torch.maximum(best, fit(X, Umask, K, v0, 'nce', args.nce_steps, args.nce_lr))
        # происхождение чужих книг в выдаче одного CE
        m = F.normalize(cn[A] + cn[B], dim=1)
        sc = m @ cn.T
        r = torch.arange(len(pb), device=dev)
        bm = sc >= torch.minimum(sc[r, A], sc[r, B])[:, None]
        bm[r, A] = False
        bm[r, B] = False
        top = S_ce.topk(int(K.max()), 1).indices
        inK = torch.arange(top.shape[1], device=dev)[None, :] < K[:, None]
        foreign = ~Umask.gather(1, top) & inK
        nf = foreign.sum(1)
        betw = (foreign & bm.gather(1, labt[top])).sum(1) / nf.clamp(min=1)
        betw = torch.where(nf > 0, betw, torch.full_like(betw, float('nan')))
        n_betw_cl = bm.sum(1)
        for i, (a, b, kind) in enumerate(pb):
            na, nb = int(sizes[a]), int(sizes[b])
            single = float((lab[ctop[a][:na]] == a).mean())
            two = two_lists(ctop[a], ctop[b], na, nb)
            two_p = float(np.isin(lab[two], [a, b]).mean())
            rows.append({'пары': kind, 'A': a, 'B': b, '|A|': na, '|B|': nb,
                         'cos центров (1024)': None, 'один кластер': single, 'два CE': two_p,
                         'один CE': ce[i].item(), 'один MSE': mse[i].item(), 'лучший вектор': best[i].item(),
                         'доля чужих из «между»': betw[i].item(), 'кластеров «между»': int(n_betw_cl[i])})
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(['пространство', 'k', 'd', 'пары'], sort=False)
    out = g[['один кластер', 'два CE', 'один CE', 'один MSE', 'лучший вектор']].mean() * 100
    out['Δ CE, п.п.'] = out['два CE'] - out['один CE']
    out['Δ CE отн., %'] = out['Δ CE, п.п.'] / out['два CE'] * 100
    out['Δ MSE, п.п.'] = out['два CE'] - out['один MSE']
    out['чужие из «между», %'] = g['доля чужих из «между»'].mean() * 100
    out['пар'] = g.size()
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ks', type=int, nargs='+', default=[50, 200, 500, 2000])
    ap.add_argument('--dims', type=int, nargs='+', default=[1024, 256, 64, 16])
    ap.add_argument('--spaces', nargs='+', default=['real', 'null'], choices=['real', 'null'])
    ap.add_argument('--n-uniform', type=int, default=1000)
    ap.add_argument('--n-near', type=int, default=500)
    ap.add_argument('--min-size', type=int, default=10)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--nce-steps', type=int, default=1000)
    ap.add_argument('--nce-lr', type=float, default=0.5)
    ap.add_argument('--no-best', action='store_true', help='без nce-оптимизации лучшего вектора (быстрее)')
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(ROOT / 'checkpoints/books_between_catalog.csv'))
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    items = pd.read_parquet(ROOT / 'data/processed/books/items.parquet', columns=['parent_asin'])
    genre = {}
    with open(ROOT / 'data/processed/books_llm/books.jsonl', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            genre[r['parent_asin']] = r.get('genre') or 'unknown'
    unknown = (items['parent_asin'].map(genre).fillna('unknown') == 'unknown').to_numpy()

    E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                     dtype=torch.float32, device=dev)
    N = E.shape[0]
    X0 = F.normalize(E, dim=1)
    X0 = X0 - X0.mean(0)
    _, S, Vh = torch.linalg.svd(X0, full_matrices=False)
    P = X0 @ Vh.T                                             # реальные данные в координатах PCA
    spaces = {}
    if 'real' in args.spaces:
        spaces['real'] = (F.normalize(E - E.mean(0), dim=1), P)       # пространство k-means — как у books_kmeans_c*
    if 'null' in args.spaces:
        gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
        G = torch.randn(N, P.shape[1], device=dev, generator=gen) * (S / np.sqrt(N))[None, :]
        spaces['null'] = (F.normalize(G, dim=1), G)

    frames, ucos = [], []
    for space, (Xfull, Pc) in spaces.items():
        for k in args.ks:
            lab = labels(k, Xfull) if space == 'real' else kmeans(Xfull, k, seed=args.seed)
            labt = torch.as_tensor(lab, device=dev)
            sizes = np.bincount(lab, minlength=k)
            ok = sizes >= args.min_size
            if space == 'real':
                unk = np.bincount(lab, weights=unknown, minlength=k) / np.maximum(sizes, 1)
                ok &= unk <= 0.5
            valid = np.flatnonzero(ok)
            cen = F.normalize(torch.zeros(k, Xfull.shape[1], device=dev).index_add_(0, labt, Xfull), dim=1)
            pairs = sample_pairs(valid, cen, args.n_uniform, args.n_near, np.random.default_rng(args.seed))
            pcos = np.array([(cen[a] @ cen[b]).item() for a, b, _ in pairs])
            if space == 'real':
                ucos.append(pd.DataFrame({'k': k, 'cos центров (1024)': user_pair_cos(val, lab, cen)}))
            print(f'{space} k={k}: кластеров {k}, годных {len(valid)} (размер медиана {np.median(sizes[valid]):g})', flush=True)
            for d in args.dims:
                t0 = time.time()
                X = F.normalize(Pc[:, :d], dim=1)
                df = run_pairs(X, labt, lab, sizes, pairs, args)
                df['cos центров (1024)'] = pcos
                df.insert(0, 'd', d)
                df.insert(0, 'k', k)
                df.insert(0, 'пространство', space)
                frames.append(df)
                s = summary(df)
                for _, r in s.iterrows():
                    print(f'  {space} k={k} d={d} {r["пары"]}: один кластер {r["один кластер"]:.1f}, два CE {r["два CE"]:.1f}, '
                          f'один CE {r["один CE"]:.1f}, MSE {r["один MSE"]:.1f}, лучший {r["лучший вектор"]:.1f}, '
                          f'Δ CE {r["Δ CE, п.п."]:.1f} ({r["Δ CE отн., %"]:.0f} %), чужие из «между» '
                          f'{r["чужие из «между», %"]:.0f} %   [{time.time() - t0:.0f} с]', flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(args.out, index=False)
    if ucos:
        pd.concat(ucos, ignore_index=True).to_csv(args.out.removesuffix('.csv') + '_userpairs.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    pd.set_option('display.max_rows', 200)
    print(summary(df).round(1).to_string(index=False))


if __name__ == '__main__':
    main()
