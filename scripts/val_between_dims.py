"""
Books val: появляется ли проблема «между интересами», если сжать пространство Qwen до d измерений.

Сжатие двумя способами:
  pca — центрированные нормированные эмбеддинги → первые d главных компонент → нормировка;
  mrl — первые d координат сырого эмбеддинга (Qwen3-Embedding обучен с Matryoshka) → нормировка →
        центрирование → нормировка.
Кластеры-интересы фиксированы — k-means из полного пространства (checkpoints/books_kmeans_c{k}.npy), чтобы
сравнивать одни и те же интересы; центр кластера и выдача — в сжатом пространстве, по косинусу.

Для каждого (способ, d, k), как в scripts/val_between_clusters.py:
  геометрия — косинус центров; доля пар кластеров (всех и пар интересов пользователей), между которыми лежит
    хотя бы один чужой кластер: ⟨m, c_C⟩ ≥ min(⟨m, c_A⟩, ⟨m, c_B⟩), m = норм(c_A + c_B);
  выдача — у пользователей с ответами в ≥ 2 кластерах: «середина A и B» (top-50), «A и B по 25», «только A»,
    «среднее ответов» (подглядывание); Recall@50 по ответам и доля top-50 из чужих кластеров (не A, не B и не
    кластеры истории).
  запросы по центрам кластеров ответов (известны кластеры ответов и их число, но не книги): 1 вектор — среднее
    центров с весами по числу ответов; вектор на кластер — центр каждого, мест в top-50 пропорционально числу
    ответов. Разрыв между ними — цена усреднения разных интересов при одинаковой информации.

    python scripts/val_between_dims.py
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


def user_pairs(val: pd.DataFrame, lab: np.ndarray, k: int, dev) -> dict:
    """Пользователи с ответами в ≥ 2 кластерах: A, B, ответы (паддинг −1), маска кластеров истории без A, B."""
    us, ca, cb, ans = [], [], [], []
    for u, (h, a) in enumerate(zip(val['seq'], val['targets'])):
        a = np.asarray(a)
        cl, cnt = np.unique(lab[a], return_counts=True)
        if len(cl) < 2:
            continue
        o = np.argsort(-cnt, kind='stable')              # A — больше всего ответов (ничья — меньший номер), B — второй
        x, y = sorted((int(cl[o[0]]), int(cl[o[1]])))
        us.append(u); ca.append(x); cb.append(y); ans.append(a)
    n, fmax = len(us), max(len(a) for a in ans)
    ans_pad = np.full((n, fmax), -1, dtype=np.int64)
    hmask = np.zeros((n, k), dtype=bool)
    for i, u in enumerate(us):
        ans_pad[i, :len(ans[i])] = ans[i]
        hmask[i, lab[np.asarray(val['seq'].iloc[u])]] = True
    ca, cb = np.array(ca), np.array(cb)
    hmask[np.arange(n), ca] = False
    hmask[np.arange(n), cb] = False
    t = lambda x: torch.as_tensor(x, device=dev)
    return {'ca': t(ca), 'cb': t(cb), 'ans': t(ans_pad), 'hmask': t(hmask)}


def between_count(cen: torch.Tensor, A: torch.Tensor, B: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """Число чужих кластеров «между» A и B для каждой пары."""
    out = []
    for s in range(0, len(A), chunk):
        a, b = A[s:s + chunk], B[s:s + chunk]
        sc = F.normalize(cen[a] + cen[b], dim=1) @ cen.T
        r = torch.arange(len(a), device=cen.device)
        thr = torch.minimum(sc[r, a], sc[r, b])
        out.append((sc >= thr[:, None]).sum(1) - (sc[r, a] >= thr).long() - (sc[r, b] >= thr).long())
    return torch.cat(out).clamp(min=0)


def analyze(X: torch.Tensor, labt: torch.Tensor, k: int, P: dict, bs: int = 2048) -> dict:
    cen = F.normalize(torch.zeros(k, X.shape[1], device=X.device).index_add_(0, labt, X), dim=1)
    A, B = torch.triu_indices(k, k, 1, device=X.device)
    C = cen @ cen.T
    res = {'cos центров': C[A, B].median().item(),
           'пар с «между», %': (between_count(cen, A, B) > 0).float().mean().item() * 100,
           'пар польз. с «между», %': (between_count(cen, P['ca'], P['cb']) > 0).float().mean().item() * 100}
    names = ('mid', 'split', 'A', 'ans')
    rec = {q: [] for q in names}
    forg = {q: [] for q in names}
    n = len(P['ca'])
    for s in range(0, n, bs):
        ia, ib, ans, hm = P['ca'][s:s + bs], P['cb'][s:s + bs], P['ans'][s:s + bs], P['hmask'][s:s + bs]
        valid = ans >= 0
        qa = F.normalize(X[ans.clamp(min=0)].mul(valid[..., None]).sum(1), dim=1)
        tops = {'mid': (F.normalize(cen[ia] + cen[ib], dim=1) @ X.T).topk(50, 1).indices,
                'split': torch.cat([(cen[ia] @ X.T).topk(25, 1).indices, (cen[ib] @ X.T).topk(25, 1).indices], 1),
                'A': (cen[ia] @ X.T).topk(50, 1).indices,
                'ans': (qa @ X.T).topk(50, 1).indices}
        for q, top in tops.items():
            hit = (ans[:, :, None] == top[:, None, :]).any(2) & valid
            rec[q].append(hit.sum(1) / valid.sum(1))
            lt = labt[top]
            own = (lt == ia[:, None]) | (lt == ib[:, None]) | hm.gather(1, lt)
            forg[q].append((~own).float().mean(1))
    for q in names:
        res[f'R@50 {q}'] = torch.cat(rec[q]).mean().item() * 100
    for q in ('mid', 'split', 'A'):
        res[f'чужие {q}, %'] = torch.cat(forg[q]).mean().item() * 100
    one, multi = centroid_queries(X, labt, cen, P)
    res['R@50 центры: 1 вектор'] = one * 100
    res['R@50 центры: вектор на кластер'] = multi * 100
    return res


def quotas(sizes: np.ndarray, total: int = 50) -> np.ndarray:
    """Места пропорционально размерам групп; остаток — по наибольшему остатку (ничья — раньше идущая группа)."""
    exact = sizes / sizes.sum() * total
    q = np.floor(exact).astype(int)
    rest = total - q.sum()
    q[np.argsort(-(exact - q), kind='stable')[:rest]] += 1
    return q


def centroid_queries(X: torch.Tensor, labt: torch.Tensor, cen: torch.Tensor, P: dict, bs: int = 512) -> tuple[float, float]:
    """Запросы по центрам кластеров ответов (известно, в каких кластерах ответы и сколько их, но не сами книги):
    1 вектор — норм(Σ_ответов c_кластер), т. е. среднее центров с весами по числу ответов; вектор на кластер —
    центр каждого кластера ответов, мест в top-50 пропорционально числу ответов; списки сливаются без повторов
    (кластер с бо́льшей квотой выбирает первым), недобор добирается по кругу. → (Recall@50 одного, многих)."""
    rec1, rec = [], []
    for s in range(0, len(P['ca']), bs):
        ans = P['ans'][s:s + bs]
        valid = ans >= 0
        la = labt[ans.clamp(min=0)]
        same = valid[:, :, None] & valid[:, None, :] & (la[:, :, None] == la[:, None, :])
        # i — представитель кластера, если раньше него нет ответа из того же кластера
        rep = valid & ~(same & torch.ones_like(same).tril(-1)).any(2)
        size = same.sum(2)
        q1 = F.normalize((cen[la] * valid[..., None]).sum(1), dim=1)
        top1 = (q1 @ X.T).topk(50, 1).indices
        rec1.append(((ans[:, :, None] == top1[:, None, :]).any(2) & valid).sum(1) / valid.sum(1))
        top = torch.einsum('uid,nd->uin', cen[la], X).topk(50, 2).indices.cpu().numpy()   # (u, |F|max, 50)
        rep_np, size_np, ans_np, valid_np = rep.cpu().numpy(), size.cpu().numpy(), ans.cpu().numpy(), valid.cpu().numpy()
        for u in range(len(ans_np)):
            r = np.flatnonzero(rep_np[u])
            qu = quotas(size_np[u, r].astype(float))
            order = np.argsort(-qu, kind='stable')
            taken, chosen = set(), []
            for g in order:
                got, lst = 0, top[u, r[g]]
                for it in lst:
                    if got == qu[g]:
                        break
                    if it not in taken:
                        taken.add(it); chosen.append(it); got += 1
            if len(chosen) < 50:                                 # редкий случай: список группы исчерпан повторами
                for it in top[u, r].T.ravel():
                    if len(chosen) == 50:
                        break
                    if it not in taken:
                        taken.add(it); chosen.append(it)
            a = ans_np[u][valid_np[u]]
            rec.append(np.isin(a, chosen).mean())
    return torch.cat(rec1).mean().item(), float(np.mean(rec))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dims', type=int, nargs='+', default=[1024, 512, 256, 128, 64, 32, 16, 8])
    ap.add_argument('--k', type=int, nargs='+', default=[50, 500])
    ap.add_argument('--methods', nargs='+', default=['pca', 'mrl'], choices=['pca', 'mrl'])
    ap.add_argument('--out', default=str(ROOT / 'checkpoints/books_between_dims.csv'))
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                     dtype=torch.float32, device=dev)
    X0 = F.normalize(E, dim=1)
    X0 = X0 - X0.mean(0)
    _, S, Vh = torch.linalg.svd(X0, full_matrices=False)
    var = (S ** 2).cumsum(0) / (S ** 2).sum()

    labs = {k: np.load(ROOT / f'checkpoints/books_kmeans_c{k}.npy') for k in args.k}
    pairs = {k: user_pairs(val, labs[k], k, dev) for k in args.k}
    rows = []
    for d in args.dims:
        spaces = {}
        if 'pca' in args.methods:
            spaces['pca'] = F.normalize(X0 @ Vh[:d].T, dim=1)
        if 'mrl' in args.methods:
            Et = F.normalize(E[:, :d], dim=1)
            spaces['mrl'] = F.normalize(Et - Et.mean(0), dim=1)
        for method, X in spaces.items():
            for k in args.k:
                r = analyze(X, torch.as_tensor(labs[k], device=dev), k, pairs[k])
                rows.append({'k': k, 'сжатие': method, 'd': d, 'дисп. PCA, %': var[d - 1].item() * 100, **r})
                print(f'k={k} {method} d={d}: ' + ', '.join(f'{c} {v:.2f}' for c, v in r.items()), flush=True)
    df = pd.DataFrame(rows).sort_values(['k', 'сжатие', 'd'], ascending=[True, True, False])
    df.to_csv(args.out, index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(f'\nпользователей с ответами в ≥ 2 кластерах: ' + ', '.join(f'k={k}: {len(p["ca"]):,}' for k, p in pairs.items()))
    print(df.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
