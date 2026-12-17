"""
Лог-правдоподобие настоящих ответов по книгам (по всему каталогу) на первых --users пользователях test
(scripts/truth_split.py): среднее ln q(ответ | история) по всем ответам (до 5 на пользователя, без повторов). По части 1
docs/sasrec_diffusion_synthetic.md разность LL двух моделей → разность их KL до распределения ответов (смесь
позиционных маргиналов следующих книг), так что это сравнение близости распределений, а не ранжирования.

Распределения:
    SASRec     — softmax логитов по всему каталогу: при τ = 1 (своя температура) и при подобранном τ;
    частоты    — COSMOS (--freq ПОДПИСЬ=npz из scripts/books_diffusion_p.py, округление l2): (N_i + α) / (K + α·|I|);
    популярность до отсечки — (n_i + α) / (n + α·|I|);
    равномерное — −ln |I|.
Подбор τ и α — кросс-фиттинг по пользователям: две половины (сид 0), параметр берётся лучший по LL на другой половине,
так что ни один ответ не участвует в выборе собственного параметра. Пользователи — общие для всех npz.

Вывод: LL по всем ответам и отдельно по тёплым / новым книгам, «во сколько раз вероятнее равномерного» (exp ΔLL),
доля ответов без единого сэмпла; разности с SASRec и 95 % бутстреп по пользователям.
--clusters 50 200 500 — то же по кластерам интересов: q(c) = Σ_{i∈c} q(i) у той же модели, у счётчиков —
(C_c + α·|c|) / (K + α·N) (сглаживание книг, просуммированное по кластеру), равномерное — |c| / N.

    python scripts/item_ll.py --sasrec configs/books_temporal/sasrec_text_s1024_dot.yaml:best.pt \\
        --freq "COSMOS K=1000=checkpoints/books_temporal/cosmos_text_s1024_mse/diffusion_p_best_M1000_test5000.npz" \\
               "COSMOS K=10000=checkpoints/books_temporal/cosmos_text_s1024_mse/diffusion_p_best_M10000_test5000.npz"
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

from eval_test import load                                  # noqa: E402
from teacher_calibrate import batches                       # noqa: E402
from truths import test_users, warm_items                   # noqa: E402

N = 55926
TAUS = np.exp(np.linspace(np.log(0.25), np.log(4.0), 41))
ALPHAS = 10.0 ** np.linspace(-4, 3, 36)             # частоты: K = 10³–10⁴ сэмплов
ALPHAS_POP = 10.0 ** np.linspace(-2, 5, 36)         # популярность: ~10⁶ взаимодействий, новым книгам нужен большой α


def crossfit(L: np.ndarray, fold_ans: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """L (ответы, параметры): для ответов половины f — столбец, лучший по среднему LL на другой половине."""
    out, picks = np.empty(len(L)), []
    for f in (0, 1):
        j = int(np.argmax(L[fold_ans != f].mean(0)))
        picks.append(j)
        out[fold_ans == f] = L[fold_ans == f, j]
    return out, picks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sasrec', help='конфиг[:чекпойнт] SASRec')
    ap.add_argument('--freq', nargs='*', default=[], help='ПОДПИСЬ=путь.npz (округление l2)')
    ap.add_argument('--clusters', type=int, nargs='*', default=[],
                    help='ещё LL по кластерам k-means c<k> (checkpoints/books_kmeans_c<k>.npy): вероятность кластера — '
                         'сумма вероятностей его книг, сглаживание и кросс-фиттинг те же')
    ap.add_argument('--users', type=int, default=5000)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.chdir(ROOT)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---------------- пользователи и ответы ----------------
    users = test_users(args.users)
    freqs = []
    for spec in args.freq:
        label, _, path = spec.partition('=')
        if '=' in path and not Path(path).exists():                              # подпись сама с «=»: K=1000=путь
            extra, _, path = path.partition('=')
            label = f'{label}={extra}'
        z = np.load(path)
        if 'l2_ptr' not in z.files:
            raise ValueError(f'{path}: нет округления l2 (есть {z.files})')
        freqs.append((label, z))
    common = set(users.tolist())
    for _, z in freqs:
        common &= set(z['users'].tolist())
    users = np.array([u for u in users if u in common])
    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df').iloc[users].reset_index(drop=True)
    ans = [np.unique(np.asarray(t, dtype=np.int64)) for t in val['targets']]
    ans = [a[a >= 0] for a in ans]
    has = np.array([len(a) > 0 for a in ans])
    users, val, ans = users[has], val[has].reset_index(drop=True), [a for a in ans if len(a)]
    a_user = np.concatenate([np.full(len(a), i) for i, a in enumerate(ans)])
    a_item = np.concatenate(ans)
    warm = np.zeros(N, dtype=bool)
    warm[warm_items()] = True
    a_warm = warm[a_item]
    fold_user = np.random.default_rng(0).permutation(len(users)) % 2
    fold_ans = fold_user[a_user]
    print(f'пользователей {len(users):,} (общие для всех npz, с ответами), ответов {len(a_item):,} '
          f'(тёплых {a_warm.mean():.1%}); каталог {N:,}; −ln|I| = {-np.log(N):.3f}', flush=True)

    # уровни: книги (кластер = сама книга) и k-means c<k>; вероятность кластера — сумма вероятностей его книг
    LAB = {'книги': np.arange(N)}
    for k in args.clusters:
        LAB[f'c{k}'] = np.load(ROOT / f'checkpoints/books_kmeans_c{k}.npy').astype(np.int64)
    SIZE = {lv: np.bincount(lab, minlength=lab.max() + 1).astype(float) for lv, lab in LAB.items()}
    A_C = {lv: lab[a_item] for lv, lab in LAB.items()}                               # кластер каждого ответа
    res = {lv: {'равномерное': np.log(SIZE[lv][A_C[lv]] / N)} for lv in LAB}
    params = {lv: {} for lv in LAB}
    zero = {lv: {} for lv in LAB}

    # ---------------- SASRec ----------------
    if args.sasrec:
        model, cfg, label = load(args.sasrec, dev)
        taus = torch.as_tensor(TAUS, dtype=torch.float32, device=dev)
        Ls = {lv: np.empty((len(a_item), len(TAUS))) for lv in LAB}
        lab_t = {lv: torch.as_tensor(lab, device=dev) for lv, lab in LAB.items() if lv != 'книги'}
        pos = 0
        for s, b in enumerate(batches(val, cfg.data.max_seq_len, cfg.data.padding_idx, args.bs, 'targets', dev)):
            lg = model._ce_logits(model(b['history'], b['mask'])).float() / model.temperature     # (B, N)
            ub = np.arange(s * args.bs, s * args.bs + lg.shape[0])
            sel = np.isin(a_user, ub)
            n_sel = int(sel.sum())
            r = torch.as_tensor(a_user[sel] - ub[0], device=dev)
            for j, t in enumerate(taus):
                lp = torch.log_softmax(lg / t, 1)
                Ls['книги'][pos:pos + n_sel, j] = lp[r, torch.as_tensor(a_item[sel], device=dev)].cpu().numpy()
                if lab_t:
                    p = lp.exp()
                    for lv, lt in lab_t.items():
                        m = torch.zeros(p.shape[0], len(SIZE[lv]), device=dev).index_add_(1, lt, p)
                        c = torch.as_tensor(A_C[lv][sel], device=dev)
                        Ls[lv][pos:pos + n_sel, j] = m[r, c].clamp(min=1e-30).log().cpu().numpy()
            pos += n_sel
        assert pos == len(a_item)
        j1 = int(np.argmin(np.abs(TAUS - 1.0)))
        for lv in LAB:
            res[lv]['SASRec, τ = 1'] = Ls[lv][:, j1]
            res[lv]['SASRec, τ подобрано'], pk = crossfit(Ls[lv], fold_ans)
            params[lv]['SASRec, τ подобрано'] = f'τ = {TAUS[pk[0]]:.2f} / {TAUS[pk[1]]:.2f}'
        print(f'{label}: τ по половинам ' + '; '.join(f'{lv} {params[lv]["SASRec, τ подобрано"]}' for lv in LAB),
              flush=True)
        del model
        torch.cuda.empty_cache()

    def add_counts(name: str, C: dict, total: float, alphas: np.ndarray) -> None:
        """Сглаженные счётчики по каждому уровню: (C_c + α·|c|) / (total + α·N) — на уровне книг (N_i + α) / (K + α·N)."""
        for lv in LAB:
            sz = SIZE[lv][A_C[lv]][:, None]
            L = np.log((C[lv][:, None] + alphas[None] * sz) / (total + alphas[None] * N))
            res[lv][name], pk = crossfit(L, fold_ans)
            params[lv][name] = f'α = {alphas[pk[0]]:.2g} / {alphas[pk[1]]:.2g}'
            zero[lv][name] = (C[lv] == 0).mean()

    # ---------------- частоты COSMOS ----------------
    for label, z in freqs:
        where = {int(u): j for j, u in enumerate(z['users'])}
        ptr, item, count, K = z['l2_ptr'], z['l2_item'], z['l2_count'], int(z['M'])
        C = {lv: np.zeros(len(a_item)) for lv in LAB}
        for i, u in enumerate(users):
            j = where[int(u)]
            it, ct = item[ptr[j]:ptr[j + 1]].astype(np.int64), count[ptr[j]:ptr[j + 1]].astype(float)
            sel = a_user == i
            for lv, lab in LAB.items():
                C[lv][sel] = np.bincount(lab[it], weights=ct, minlength=len(SIZE[lv]))[A_C[lv][sel]]
        name = f'{label}' if 'K' in label else f'{label} (K = {K:,})'
        add_counts(name, C, K, ALPHAS)
        print(f'{name}: α по половинам ' + '; '.join(f'{lv} {params[lv][name]}' for lv in LAB)
              + f'; ответов без сэмплов (книги) {zero["книги"][name]:.1%}', flush=True)

    # ---------------- популярность ----------------
    train = pd.read_pickle(ROOT / 'data/processed/books_temporal/train_data.df')
    cnt = np.zeros(N)
    for seq, n in zip(train['seq'], train['len_seq']):
        np.add.at(cnt, np.asarray(seq, dtype=np.int64)[-n:], 1)
    np.add.at(cnt, train['next'].to_numpy(dtype=np.int64), 1)
    add_counts('популярность до отсечки',
               {lv: np.bincount(lab, weights=cnt, minlength=len(SIZE[lv]))[A_C[lv]] for lv, lab in LAB.items()},
               cnt.sum(), ALPHAS_POP)

    # ---------------- сводка по уровням ----------------
    pd.set_option('display.width', 250)
    rng = np.random.default_rng(0)
    n_u = np.bincount(a_user, minlength=len(users))
    for lv in LAB:
        u0 = res[lv]['равномерное'].mean()
        rows = []
        for name, x in res[lv].items():
            rows.append({'распределение': name, 'LL все': x.mean(), 'LL тёплые': x[a_warm].mean(),
                         'LL новые': x[~a_warm].mean(), 'выигрыш над равн.': x.mean() - u0,
                         '× равномерного': np.exp(x.mean() - u0),
                         'без сэмплов, %': 100 * zero[lv][name] if name in zero[lv] else np.nan,
                         'параметр (половины)': params[lv].get(name, '')})
        tab = pd.DataFrame(rows).set_index('распределение').sort_values('LL все', ascending=False)
        ref = 'SASRec, τ подобрано' if 'SASRec, τ подобрано' in res[lv] else None
        if ref is not None:
            tab['доля выигрыша SASRec, %'] = 100 * tab['выигрыш над равн.'] / tab.loc[ref, 'выигрыш над равн.']
        title = 'по книгам' if lv == 'книги' else f'по кластерам {lv} ({len(SIZE[lv])} шт.)'
        print(f'\n=== LL настоящих ответов {title}, наты (среднее по {len(a_item):,} ответам)')
        print(tab.round(3).to_string())
        if ref is not None:
            print(f'--- {ref} − другое (> 0 — SASRec ближе к ответам), 95 % бутстреп по пользователям')
            for name, x in res[lv].items():
                if name == ref:
                    continue
                s_u = np.bincount(a_user, weights=res[lv][ref] - x, minlength=len(users))
                bs = []
                for _ in range(args.boot):
                    idx = rng.integers(0, len(users), len(users))
                    bs.append(s_u[idx].sum() / n_u[idx].sum())
                print(f'  {name:32s} {s_u.sum() / n_u.sum():+.3f} '
                      f'[{np.quantile(bs, 0.025):+.3f}; {np.quantile(bs, 0.975):+.3f}]')

    out = args.out or ROOT / f'checkpoints/books_truth/item_ll_test{args.users}.csv'
    pd.DataFrame({'польз.': users[a_user], 'книга': a_item, 'тёплая': a_warm, 'половина': fold_ans,
                  **{(k if lv == 'книги' else f'{lv}: {k}'): v for lv in LAB for k, v in res[lv].items()}}
                 ).to_csv(out, index=False)
    print(f'→ {out}')


if __name__ == '__main__':
    main()
