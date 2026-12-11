"""
Books val: лежат ли между кластерами-интересами пользователя чужие кластеры, и что достаёт «серединный» вектор.

Кластеры — k-means в центрированном пространстве Qwen (checkpoints/books_kmeans_c{k}.npy), центр кластера —
нормированное среднее его книг; выдача — по косинусу.
1. Геометрия: для пары кластеров (A, B) середина m = норм(c_A + c_B); «между» — кластеры C, у которых
   ⟨m, c_C⟩ ≥ min(⟨m, c_A⟩, ⟨m, c_B⟩). По всем парам и по парам, которые встречаются у пользователей
   (два кластера с наибольшим числом ответов); релевантность промежуточных кластеров — есть ли они в истории.
2. Выдача: у пользователей с ответами в ≥ 2 кластерах — запросы «середина A и B» (top-50), «A и B по 25 мест»,
   «только A» (top-50); состав top-50 (книги из A, из B, из других кластеров истории, из чужих кластеров) и
   Recall@50 по ответам пользователя. Для ориентира — среднее эмбеддингов самих ответов (подглядывание).

    python scripts/val_between_clusters.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
dev = torch.device('cuda')


def main() -> None:
    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    E = torch.tensor(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb')), device=dev)
    X = torch.nn.functional.normalize(E - E.mean(0), dim=1)
    hist = [np.asarray(s) for s in val['seq']]
    ans = [np.asarray(t) for t in val['targets']]
    pd.set_option('display.width', 250)

    for k in (50, 500):
        lab = np.load(ROOT / f'checkpoints/books_kmeans_c{k}.npy')
        labt = torch.as_tensor(lab, device=dev)
        cen = torch.nn.functional.normalize(torch.zeros(k, X.shape[1], device=dev).index_add_(0, labt, X), dim=1)
        C = (cen @ cen.T).cpu().numpy()

        # --- 1. геометрия по всем парам
        A, B = np.triu_indices(k, 1)
        m = torch.nn.functional.normalize(cen[A] + cen[B], dim=1)
        sc = m @ cen.T                                                    # (пары, k)
        thr = torch.minimum(sc[torch.arange(len(A)), A], sc[torch.arange(len(A)), B])
        between = (sc >= thr[:, None]).cpu().numpy()
        between[np.arange(len(A)), A] = False
        between[np.arange(len(A)), B] = False
        nb_all = between.sum(1)
        pair_id = {(a, b): i for i, (a, b) in enumerate(zip(A, B))}
        print(f'\n{"=" * 100}\nk = {k}: косинус между центрами кластеров — медиана {np.median(C[A, B]):.2f}, '
              f'q90 {np.quantile(C[A, B], .9):.2f}')
        print(f'  1. Все пары кластеров ({len(A):,}): «между» есть хотя бы один кластер у {np.mean(nb_all > 0):.0%}; '
              f'число промежуточных: медиана {np.median(nb_all):g}, q90 {np.quantile(nb_all, .9):g}, max {nb_all.max()}')

        # пары пользователей
        users, rows = [], []
        for u, (h, a) in enumerate(zip(hist, ans)):
            cl, cnt = np.unique(lab[a], return_counts=True)
            if len(cl) < 2:
                continue
            o = np.argsort(-cnt, kind='stable')
            ca, cb = sorted((int(cl[o[0]]), int(cl[o[1]])))
            users.append((u, ca, cb))
        bw, rel = [], []
        for u, ca, cb in users:
            mids = np.flatnonzero(between[pair_id[(ca, cb)]])
            bw.append(len(mids))
            if len(mids):
                own = set(lab[hist[u]]) | set(lab[ans[u]])
                rel.append(np.mean([c in own for c in mids]))
        bw = np.array(bw)
        ucos = np.array([C[a, b] for _, a, b in users])
        print(f'     Пары у пользователей ({len(users):,} польз. с ответами в ≥ 2 кластерах; косинус центров медиана '
              f'{np.median(ucos):.2f}): промежуточный кластер есть у {np.mean(bw > 0):.0%}; число: медиана '
              f'{np.median(bw):g}, q90 {np.quantile(bw, .9):g}; доля промежуточных, бывших в истории/ответах '
              f'пользователя, {np.mean(rel) if rel else float("nan"):.0%}')

        # --- 2. выдача
        res = {q: [] for q in ('середина A,B', 'A и B по 25', 'только A', 'среднее ответов (подглядывание)')}
        comp = {q: [] for q in res}
        for s in range(0, len(users), 1024):
            chunk = users[s:s + 1024]
            ia = torch.as_tensor([c[1] for c in chunk], device=dev)
            ib = torch.as_tensor([c[2] for c in chunk], device=dev)
            # A — кластер с наибольшим числом ответов (при равенстве — меньший номер); B — второй
            q_mid = torch.nn.functional.normalize(cen[ia] + cen[ib], dim=1)
            tops = {'середина A,B': (q_mid @ X.T).topk(50, 1).indices,
                    'только A': (cen[ia] @ X.T).topk(50, 1).indices,
                    'A и B по 25': torch.cat([(cen[ia] @ X.T).topk(25, 1).indices, (cen[ib] @ X.T).topk(25, 1).indices], 1)}
            q_ans = torch.nn.functional.normalize(torch.stack([X[torch.as_tensor(ans[u], device=dev)].mean(0)
                                                               for u, _, _ in chunk]), dim=1)
            tops['среднее ответов (подглядывание)'] = (q_ans @ X.T).topk(50, 1).indices
            for name, top in tops.items():
                top = top.cpu().numpy()
                for (u, ca, cb), t in zip(chunk, top):
                    res[name].append(np.isin(ans[u], t).mean())
                    lt = lab[t]
                    hcl = set(lab[hist[u]]) - {ca, cb}
                    comp[name].append(((lt == ca).mean(), (lt == cb).mean(),
                                       np.isin(lt, list(hcl)).mean() if hcl else 0.0,
                                       (~np.isin(lt, list(hcl | {ca, cb}))).mean()))
        rows = []
        for name in res:
            c = np.array(comp[name]).mean(0)
            rows.append({'запрос': name, 'Recall@50': round(np.mean(res[name]) * 100, 2),
                         'top-50 из A': f'{c[0]:.0%}', 'из B': f'{c[1]:.0%}', 'из других кластеров истории': f'{c[2]:.0%}',
                         'из чужих кластеров': f'{c[3]:.0%}'})
        print(f'  2. Выдача у {len(users):,} пользователей (A — кластер с наибольшим числом ответов, B — второй):')
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
