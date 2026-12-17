"""
Попадание в интересы на первых --users пользователях test (те же 5000, что в eval_test.py): ошибка выдачи делится на
«не тот интерес» и «не та книга внутри интереса». Интерес — кластер k-means книг в S_1024 (checkpoints/books_kmeans_c<k>,
по умолчанию c50 ≈ жанры, c200, c500). Единица — (пользователь, кластер ответа): ответы (первые ≤ 5 книг после отсечки)
одного кластера склеиваются. Интерес «старый», если в истории (последние 49 книг, как у моделей) есть книга этого
кластера, иначе «новый».

1. Сэмпл. Каждый способ даёт точки (книги или векторы) с весами; кластер точки — кластер ближайшей книги (dot в S_1024):
     P(верный интерес) — вес точек в кластере единицы (у «любой» — сумма по кластерам ответов пользователя);
     ранг            — при попадании: место лучшего ответа кластера среди книг кластера по близости к точке, делённое
                       на (размер − 1): 0 — ответ ближайший, 0,5 — случайно; среднее по попавшим точкам с весами.
   Способы: случайная книга истории (все книги истории с весом 1/n — точное ожидание), последняя книга истории,
   первая книга SASRec (его выдача, без гиперпараметров), книга из softmax SASRec при τ = 1 и τ* (см. п. 2), COSMOS —
   --samples сэмплов DDPM и шаг из нуля, книга ∝ популярности до отсечки и равномерно случайная книга (уровень
   случайности). У softmax, популярности и случайной книги ожидание точное: P — масса кластера, ранг — среднее по
   книгам кластера с их весами.
2. Распределение. Масса способа на кластерах; на единицу — масса её кластера и место кластера среди всех по массе
   (ничьи случайно) → Recall@1/5/10 кластеров. Способы: история (доля книг), популярность, равномерно, SASRec softmax
   при τ = 1 (своя температура обучения) и при τ*, подобранном по правдоподобию ответов на val-calib (не test),
   COSMOS — частоты из --freq (books_diffusion_p.py, округление l2) и доля своих --samples сэмплов.
   COSMOS «шаг из шума» (x ~ N(0, I), один вызов денойзера при t = T − 1): --onestep-M сэмплов на пользователя →
   частоты (п. 2; сохраняются в npz для eval_test.py --freq), первые --samples из них — точки п. 1.
3. Форма сэмпла: cos с ближайшей книгой у сэмплов COSMOS (цепочка, шаг из шума) и шага из нуля против cos книги
   с ближайшей другой книгой.

    python scripts/interest_hits.py --sasrec configs/books_temporal/sasrec_text_s1024_dot.yaml:best.pt \\
        --cosmos configs/books_temporal/cosmos_text_s1024_mse.yaml:best.pt \\
        --freq checkpoints/books_temporal/cosmos_text_s1024_mse/diffusion_p_best_M1000_test5000.npz

Выход: checkpoints/books_truth/interest_hits_test<N>_{sample,dist}.csv (по единицам) и сводки в stdout.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_test import load, one_step                        # noqa: E402
from teacher_calibrate import batches                       # noqa: E402
from train import EVAL_SEED, seeded                         # noqa: E402
from truths import SPLIT, test_users                        # noqa: E402

N, L = 55926, 49
TAUS = np.exp(np.linspace(np.log(0.25), np.log(4.0), 41))


def nearest(S: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ближайшая книга по dot (векторы V нормированы) и её cos."""
    out = [(V[s:s + 4096] @ S.T).max(1) for s in range(0, len(V), 4096)]
    return torch.cat([o.indices for o in out]), torch.cat([o.values for o in out])


@torch.no_grad()
def calibrate_tau(model, allval: pd.DataFrame, n_users: int, bs: int, dev) -> tuple[float, float, float]:
    """τ* по средней −log p ответов (все ответы) на первых n_users val-calib: (τ*, NLL(τ*), NLL(1))."""
    rows = np.load(SPLIT / 'val_calib_rows.npy')[:n_users]
    nll, cnt = torch.zeros(len(TAUS), dtype=torch.float64, device=dev), 0
    taus = torch.as_tensor(TAUS, dtype=torch.float32, device=dev)
    for b in batches(allval.iloc[rows], L, N, bs, 'targets', dev):
        lg = model._ce_logits(model(b['history'], b['mask'])).float() / model.temperature
        tg = b['targets']
        ok = tg >= 0
        for j, t in enumerate(taus):
            lp = torch.log_softmax(lg / t, 1).gather(1, tg.clamp(min=0))
            nll[j] -= lp[ok].double().sum()
        cnt += int(ok.sum())
    nll = (nll / cnt).cpu().numpy()
    j1 = int(np.argmin(np.abs(TAUS - 1.0)))
    return float(TAUS[nll.argmin()]), float(nll.min()), float(nll[j1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sasrec', help='конфиг[:чекпойнт] одновекторной модели')
    ap.add_argument('--cosmos', help='конфиг[:чекпойнт] COSMOS')
    ap.add_argument('--freq', type=Path, help='npz частот COSMOS (scripts/books_diffusion_p.py), округление l2')
    ap.add_argument('--samples', type=int, default=10, help='сэмплов COSMOS на пользователя')
    ap.add_argument('--onestep-M', type=int, default=1000,
                    help='сэмплов «шаг из шума» на пользователя для частот (0 — не считать); первые --samples из них '
                         'идут в п. 1; частоты сохраняются в npz формата books_diffusion_p.py')
    ap.add_argument('--chunk', type=int, default=50, help='сэмплов «шаг из шума» на пользователя за один вызов')
    ap.add_argument('--levels', type=int, nargs='+', default=[50, 200, 500])
    ap.add_argument('--users', type=int, default=5000)
    ap.add_argument('--calib-users', type=int, default=3000)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.chdir(ROOT)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---------------- пространство, кластеры, популярность ----------------
    E = torch.tensor(np.asarray(pd.read_pickle(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle')),
                     dtype=torch.float32, device=dev)
    S = F.normalize(E - E.mean(0), dim=1)
    del E
    LAB = {k: torch.as_tensor(np.load(ROOT / f'checkpoints/books_kmeans_c{k}.npy'), dtype=torch.long, device=dev)
           for k in args.levels}
    MEM = {k: [torch.nonzero(lab == c).squeeze(1) for c in range(k)] for k, lab in LAB.items()}
    POS = {}
    for k in args.levels:
        POS[k] = torch.empty(N, dtype=torch.long, device=dev)
        for c, mm in enumerate(MEM[k]):
            POS[k][mm] = torch.arange(len(mm), device=dev)

    train = pd.read_pickle(ROOT / 'data/processed/books_temporal/train_data.df')
    cnt = np.zeros(N)
    for seq, n in zip(train['seq'], train['len_seq']):
        np.add.at(cnt, np.asarray(seq, dtype=np.int64)[-n:], 1)
    np.add.at(cnt, train['next'].to_numpy(dtype=np.int64), 1)
    pop = torch.as_tensor(cnt / cnt.sum(), dtype=torch.float32, device=dev)
    unif = torch.full((N,), 1.0 / N, device=dev)
    MASS = {k: {'популярность': torch.zeros(k, device=dev).index_add_(0, LAB[k], pop),
                'равномерно': torch.bincount(LAB[k], minlength=k).float() / N} for k in args.levels}

    users = test_users(args.users)
    allval = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    val = allval.iloc[users].reset_index(drop=True)

    # ---------------- модели ----------------
    sasrec = cosmos = None
    taus = {}
    if args.sasrec:
        sasrec, cfg_s, lab_s = load(args.sasrec, dev)
        assert cfg_s.data.max_seq_len == L
        t_star, nll_star, nll_1 = calibrate_tau(sasrec, allval, args.calib_users, args.bs, dev)
        print(f'{lab_s}: τ* = {t_star:.2f} по val-calib ({args.calib_users:,} польз.), −log p: τ=1 {nll_1:.3f}, '
              f'τ* {nll_star:.3f}', flush=True)
        taus = {'1': 1.0, f'τ* = {t_star:.2f}': t_star}
    if args.cosmos:
        cosmos, cfg_c, lab_c = load(args.cosmos, dev)
        assert cfg_c.data.max_seq_len == L
        cs = (F.normalize(cosmos.items.table.float(), dim=1) * S).sum(1)
        print(f'{lab_c}: cos таблицы модели с S_1024 мин {cs.min():.5f}', flush=True)
        assert cs.min() > 0.999, 'пространство COSMOS — не S_1024'
    freq = None
    if args.freq:
        z = np.load(args.freq)
        freq = ({int(u): j for j, u in enumerate(z['users'])}, z['l2_ptr'], z['l2_item'], z['l2_count'], int(z['M']))
        print(f'частоты: {args.freq}, пользователей {len(freq[0]):,}, M = {freq[4]:,}', flush=True)

    # ---------------- кэш для популярной / случайной книги ----------------
    Ccache, Rcache = {}, {}

    def book_ranks(k: int, c: int, A: torch.Tensor) -> torch.Tensor:
        """Ранг лучшего ответа A кластера c для каждой книги кластера как точки: (размер кластера,)."""
        key = (k, tuple(sorted(A.tolist())))
        if key not in Rcache:
            if (k, c) not in Ccache:
                Ccache[(k, c)] = S[MEM[k][c]] @ S[MEM[k][c]].T
            C = Ccache[(k, c)]
            thr = C[:, POS[k][A]]                                                  # (n, |A|)
            r = torch.stack([(C > thr[:, j:j + 1]).sum(1) for j in range(thr.shape[1])], 1).min(1).values.float()
            Rcache[key] = r / (len(C) - 1)
        return Rcache[key]

    def book_sampler(k: int, c: int, A: torch.Tensor, p: torch.Tensor) -> tuple[float, float]:
        """Точка — книга ∝ весам p (N,): точные P(кластер c) и ожидаемый ранг при попадании."""
        pc = p[MEM[k][c]]
        P = float(pc.sum())
        return P, float((pc * book_ranks(k, c, A)).sum() / P) if P > 0 else float('nan')

    rows1, rows2, cos_samples, cos_zero, cos_noise = [], [], [], [], []
    one_users, one_items, one_counts = [], [], []
    gen = torch.Generator(device=dev).manual_seed(0)
    with seeded(EVAL_SEED, dev):
        for s, b in enumerate(batches(val, L, N, args.bs, 'targets', dev)):
            uid = users[s * args.bs: s * args.bs + len(b['history'])]
            h, m, tg = b['history'], b['mask'], b['targets']
            B = len(uid)
            ar = torch.arange(B, device=dev)
            ui_h, pos_h = (m > 0).nonzero(as_tuple=True)
            ids_h = h[ui_h, pos_h]
            n_u = (m > 0).sum(1).float()

            # точки: имя → (V (n, d) нормированы, номер пользователя (n,), вес (n,), ближайшая книга (n,))
            pts = {'случайная книга истории': (S[ids_h], ui_h, 1.0 / n_u[ui_h], ids_h),
                   'последняя книга истории': (S[h[:, -1]], ar, torch.ones(B, device=dev), h[:, -1])}
            dist = {}                                                              # имя → (B, N) веса книг
            if sasrec is not None:
                top1 = sasrec.recommend(h, m, top_k=1)[:, 0]
                pts['SASRec: первая книга'] = (S[top1], ar, torch.ones(B, device=dev), top1)
                lg = sasrec._ce_logits(sasrec(h, m)).float() / sasrec.temperature
                for name, t in taus.items():
                    dist[f'SASRec softmax, τ {name}'] = torch.softmax(lg / t, 1)
            if cosmos is not None:
                X = cosmos.sample_many(h, m, args.samples, cfg_c.eval.num_sample_steps).float()   # (S, B, d)
                V = F.normalize(X.reshape(-1, X.shape[-1]), dim=1)
                nb, cmax = nearest(S, V)
                cos_samples.append(cmax.cpu())
                ui = ar.repeat(args.samples)
                pts[f'COSMOS: сэмпл (×{args.samples})'] = (V, ui, torch.full((len(V),), 1.0 / args.samples,
                                                                              device=dev), nb)
                Z = F.normalize(one_step(cosmos, h, m).float(), dim=1)
                nbz, cz = nearest(S, Z)
                cos_zero.append(cz.cpu())
                pts['COSMOS: шаг из нуля'] = (Z, ar, torch.ones(B, device=dev), nbz)
                Ws = torch.zeros(B, N, device=dev)
                Ws.index_put_((ui, nb), torch.full((len(nb),), 1.0 / args.samples, device=dev), accumulate=True)
                dist[f'COSMOS: доля {args.samples} сэмплов'] = Ws
                if args.onestep_M:                                                 # шаг из шума: M сэмплов
                    Mo = args.onestep_M
                    Co = torch.zeros(B, N, device=dev)
                    for s0 in range(0, Mo, args.chunk):
                        n = min(args.chunk, Mo - s0)
                        Y = F.normalize(one_step(cosmos, h, m, True, n).float(), dim=1)   # (B · n, d) по польз.
                        nby, cy = nearest(S, Y)
                        uy = ar.repeat_interleave(n)
                        Co.index_put_((uy, nby), torch.ones(len(nby), device=dev), accumulate=True)
                        if s0 == 0:                                                # первые --samples → п. 1 и 3
                            assert n >= args.samples
                            keep = (torch.arange(len(Y), device=dev) % n) < args.samples
                            pts[f'COSMOS: шаг из шума (×{args.samples})'] = (
                                Y[keep], uy[keep], torch.full((int(keep.sum()),), 1.0 / args.samples, device=dev),
                                nby[keep])
                            cos_noise.append(cy[keep].cpu())
                    dist[f'COSMOS: шаг из шума, частоты M = {Mo:,}'] = Co / Mo
                    for i in range(B):
                        nz = Co[i].nonzero().squeeze(1)
                        one_items.append(nz.cpu().numpy().astype(np.int32))
                        one_counts.append(Co[i, nz].cpu().numpy().astype(np.int32))
                        one_users.append(int(uid[i]))
            Wh = torch.zeros(B, N, device=dev)
            Wh.index_put_((ui_h, ids_h), 1.0 / n_u[ui_h], accumulate=True)
            dist = {'история': Wh, **dist}
            have = np.ones(B, dtype=bool)
            if freq is not None:
                where, ptr, item, count, M = freq
                Wf = torch.zeros(B, N, device=dev)
                for i, u in enumerate(uid):
                    if int(u) in where:
                        j = where[int(u)]
                        Wf[i, torch.as_tensor(item[ptr[j]:ptr[j + 1]].astype(np.int64), device=dev)] = \
                            torch.as_tensor(count[ptr[j]:ptr[j + 1]].astype(np.float32), device=dev) / M
                    else:
                        have[i] = False
                dist[f'COSMOS: частоты M = {M:,}'] = Wf

            tg_np, h_np, m_np = tg.cpu().numpy(), h.cpu().numpy(), m.cpu().numpy() > 0
            for k in args.levels:
                lab, lab_np = LAB[k], LAB[k].cpu().numpy()
                # единицы: (i, c, ответы кластера, старый ли интерес)
                units = []
                for i in range(B):
                    a = np.unique(tg_np[i][tg_np[i] >= 0])
                    hc = set(lab_np[h_np[i][m_np[i]]].tolist())
                    for c in np.unique(lab_np[a]):
                        units.append((i, int(c), torch.as_tensor(a[lab_np[a] == c], device=dev), int(c) in hc))

                # 1. сэмпл
                for name, (V, ui, w, nb) in pts.items():
                    key = ui.cpu().numpy().astype(np.int64) * k + lab[nb].cpu().numpy()
                    order = np.argsort(key, kind='stable')
                    ks = key[order]
                    w_np = w.cpu().numpy()
                    for i, c, A, old in units:
                        q = i * k + c
                        J = order[np.searchsorted(ks, q, 'left'):np.searchsorted(ks, q, 'right')]
                        P, rank = float(w_np[J].sum()), float('nan')
                        if len(J):
                            Jt = torch.as_tensor(J, device=dev)
                            Vj, Sc = V[Jt], S[MEM[k][c]]
                            sims, thr = Vj @ Sc.T, Vj @ S[A].T
                            r = (sims[:, :, None] > thr[:, None, :]).sum(1).min(1).values.float() / (len(Sc) - 1)
                            rank = float((w[Jt] * r).sum() / w[Jt].sum())
                        rows1.append({'уровень': k, 'способ': name, 'польз.': int(uid[i]), 'кластер': c,
                                      'старый': old, 'P': P, 'ранг': rank})
                samplers = [(f'SASRec: сэмпл softmax, τ {name}', None, f'SASRec softmax, τ {name}') for name in taus]
                samplers += [('книга ∝ популярности', pop, None), ('случайная книга', unif, None)]
                for i, c, A, old in units:
                    for name, p, dname in samplers:
                        P, rank = book_sampler(k, c, A, p if p is not None else dist[dname][i])
                        rows1.append({'уровень': k, 'способ': name, 'польз.': int(uid[i]), 'кластер': c,
                                      'старый': old, 'P': P, 'ранг': rank})

                # 2. распределение
                masses = {name: torch.zeros(B, k, device=dev).index_add_(1, lab, W) for name, W in dist.items()}
                masses['популярность'] = MASS[k]['популярность'].expand(B, k)
                masses['равномерно'] = MASS[k]['равномерно'].expand(B, k)
                for name, Mk in masses.items():
                    Mt = Mk + torch.rand(B, k, generator=gen, device=dev) * 1e-9          # ничьи случайно
                    R = torch.empty(B, k, dtype=torch.long, device=dev)
                    R.scatter_(1, Mt.argsort(1, descending=True), torch.arange(k, device=dev).expand(B, k))
                    Mk_np, R_np = Mk.cpu().numpy(), R.cpu().numpy()
                    for i, c, A, old in units:
                        if name.startswith('COSMOS: частоты') and not have[i]:
                            continue
                        rows2.append({'уровень': k, 'способ': name, 'польз.': int(uid[i]), 'кластер': c,
                                      'старый': old, 'масса': float(Mk_np[i, c]), 'место': int(R_np[i, c])})
            print(f'  {min((s + 1) * args.bs, len(users)):,} / {len(users):,}', flush=True)

    d1, d2 = pd.DataFrame(rows1), pd.DataFrame(rows2)
    out = args.out or ROOT / f'checkpoints/books_truth/interest_hits_test{len(users)}'
    out.parent.mkdir(parents=True, exist_ok=True)
    d1.to_csv(f'{out}_sample.csv', index=False)
    d2.to_csv(f'{out}_dist.csv', index=False)

    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 30)
    for k in args.levels:
        a = d1[d1['уровень'] == k]
        share_old = a.drop_duplicates(['польз.', 'кластер'])['старый'].mean()
        n_users = a['польз.'].nunique()
        print(f'\n=== c{k}: единиц {a.drop_duplicates(["польз.", "кластер"]).shape[0]:,} '
              f'(старый интерес {share_old:.0%}), пользователей {n_users:,}')
        meths = list(dict.fromkeys(a['способ']))
        t1 = pd.DataFrame({
            'P старый': a[a['старый']].groupby('способ')['P'].mean(),
            'P новый': a[~a['старый']].groupby('способ')['P'].mean(),
            'P любой': a.groupby(['способ', 'польз.'])['P'].sum().groupby('способ').mean(),
            'ранг старый': a[a['старый']].groupby('способ')['ранг'].mean(),
            'ранг новый': a[~a['старый']].groupby('способ')['ранг'].mean(),
            'попавших, %': a.groupby('способ')['ранг'].apply(lambda x: x.notna().mean() * 100),
        }).reindex(meths)
        print('1. Сэмпл: P(верный интерес) и ранг ответа внутри кластера при попадании (0 — ближайший, 0,5 — случайно)')
        print(t1.round(3).to_string())
        b2 = d2[d2['уровень'] == k]
        meths2 = list(dict.fromkeys(b2['способ']))
        t2 = pd.DataFrame({
            'масса старый': b2[b2['старый']].groupby('способ')['масса'].mean(),
            'масса новый': b2[~b2['старый']].groupby('способ')['масса'].mean(),
            'масса любой': b2.groupby(['способ', 'польз.'])['масса'].sum().groupby('способ').mean(),
            **{f'R@{r}': b2.groupby('способ')['место'].apply(lambda x, r=r: (x < r).mean()) for r in (1, 5, 10)},
            'R@10 старый': b2[b2['старый']].groupby('способ')['место'].apply(lambda x: (x < 10).mean()),
            'R@10 новый': b2[~b2['старый']].groupby('способ')['место'].apply(lambda x: (x < 10).mean()),
        }).reindex(meths2)
        print('2. Распределение: масса на кластере ответа и Recall@r кластеров (кластеры по убыванию массы)')
        print(t2.round(3).to_string())

    if cos_samples:
        ref = []
        for s in range(0, N, 4096):
            sim = S[s:s + 4096] @ S.T
            sim[torch.arange(sim.shape[0], device=dev), torch.arange(s, s + sim.shape[0], device=dev)] = -2
            ref.append(sim.max(1).values.cpu())
        q = lambda x: f'среднее {x.mean():.3f}, 10 % {x.quantile(0.1):.3f}, медиана {x.median():.3f}, 90 % {x.quantile(0.9):.3f}'
        print('\n3. Форма: cos с ближайшей книгой')
        print(f'  книга → ближайшая другая книга: {q(torch.cat(ref))}')
        print(f'  сэмпл COSMOS (цепочка):         {q(torch.cat(cos_samples))}')
        if cos_noise:
            print(f'  шаг из шума COSMOS:             {q(torch.cat(cos_noise))}')
        print(f'  шаг из нуля COSMOS:             {q(torch.cat(cos_zero))}')
    if one_users:                                                                # частоты шага из шума → npz
        path = Path(f'{out}_onestep_M{args.onestep_M}.npz')
        ptr = np.concatenate([[0], np.cumsum([len(x) for x in one_items])])
        np.savez(path, users=np.asarray(one_users), M=args.onestep_M, l2_ptr=ptr,
                 l2_item=np.concatenate(one_items), l2_count=np.concatenate(one_counts))
        sizes = np.diff(ptr)
        print(f'\nЧастоты шага из шума: разных книг на пользователя {sizes.mean():.1f} (медиана {np.median(sizes):.0f}) '
              f'из M = {args.onestep_M:,} → {path}')
    print(f'→ {out}_sample.csv, {out}_dist.csv')


if __name__ == '__main__':
    main()
