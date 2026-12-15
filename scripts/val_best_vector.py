"""
Лучший один вектор: R_max = max_v Σ_{i ∈ top50(v)} p_i — сколько ожидаемого Recall@50 вообще можно взять одним
запросом «50 ближайших к v» при истинном распределении p(· | h).

Любая модель с инференсом «v → 50 ближайших товаров» (SASRec, диффузия с одним сэмплом) получает R(v) для какого-то v,
а диффузия — его среднее по сэмплам: E_{v~q} R(v) ≤ R_max. Поэтому диффузия этого класса может обыграть SASRec, только
если R_max > R(v_SASRec), и выигрывает, если E_q R(v) > R(v_SASRec). Здесь считается:
  V*            — сумма 50 наибольших p_i (верхняя граница R_max);
  R_max         — нижняя оценка максимума: лучший из кандидатов, уточнённый оптимизацией (см. ниже);
  R(v_CE)       — идеальный SASRec: v_CE = argmax Σ p_i log softmax⟨v, e_i⟩;
  E R(сэмпл)    — идеальная диффузия с одним сэмплом: v = e_i, i ~ p (--ideal-samples сэмплов);
  E R(центры)   — сэмплер центров интересов: интерес ~ вес, v = центр.
Если R(v_CE) = V*, то v_CE оптимален (доказано). Если R_max > R(v_CE) — запас для диффузии есть (доказано примером).
Если найденный R_max ≈ R(v_CE) < V*, это лишь отсутствие найденного лучшего v.

Поиск R_max для каждого пользователя:
  1. кандидаты: v_CE; нормированное среднее p; v_CE, обученный только на 50 самых вероятных книгах; центры интересов;
     середины пар центров (--pair-top самых весомых интересов); сами книги — --item-cand самых вероятных;
  2. от v_CE и (--starts − 1) лучших остальных кандидатов — подъём по гладкой замене R:
     Σ_i p_i σ((⟨v̂, e_i⟩ − θ)/τ), θ — середина между 50-й и 51-й оценкой, τ убывает от --tau0 до --tau1;
     оценки считаются по пулу книг (--pool-p самых вероятных + --pool-s ближайших к каждому текущему v, пул
     обновляется каждые --every шагов), а точный R по всему каталогу — каждые --every шагов; берётся лучший.
Для единичных эмбеддингов порядок по l2 и по ⟨v, e⟩ совпадает, поэтому достижимые выдачи — «первые 50 по линейной
функции», ровно как у обеих моделей. Пространства S_d и истинные распределения — как в scripts/table_truth.py. fp32.

    python scripts/val_best_vector.py --truth own
    python scripts/val_best_vector.py --truth knn
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from truth_tables import K_TOP, ROOT, Setup, common_args
from val_between_purity import fit_ce
from val_ce_vs_sample import build_w
from val_ce_vs_sample_knn import build_p, history_vectors, interests

F = torch.nn.functional
KINDS = ('v_CE', 'среднее p', 'CE на top-50 p', 'центр интереса', 'середина пары центров', 'книга')


def R_full(W: torch.Tensor, X: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """W (B, N), V (B, S, d) → точный R (B, S) по всему каталогу."""
    top = torch.einsum('bsd,nd->bsn', V, X).topk(K_TOP, 2).indices                       # (B, S, 50)
    return W.gather(1, top.flatten(1)).view(top.shape).sum(2)


def candidates(W: torch.Tensor, X: torch.Tensor, v_ce: torch.Tensor, v_trunc: torch.Tensor,
               wt: torch.Tensor, cen: torch.Tensor, pair_top: int, item_cand: int) -> tuple[torch.Tensor, torch.Tensor]:
    """→ кандидаты (B, C, d) и вид каждого (B, C) (индекс в KINDS, −1 — пусто)."""
    B, d = W.shape[0], X.shape[1]
    out, kind = [], []
    for b in range(B):
        vs = [v_ce[b:b + 1], F.normalize(W[b:b + 1] @ X, dim=1), v_trunc[b:b + 1]]
        ks = [0, 1, 2]
        ids = wt[b].nonzero().squeeze(1)
        ids = ids[wt[b, ids].argsort(descending=True)]
        vs.append(cen[b, ids]); ks += [3] * len(ids)
        top = ids[:pair_top]
        if len(top) >= 2:
            pr = torch.as_tensor(list(itertools.combinations(range(len(top)), 2)), device=X.device)
            vs.append(F.normalize(cen[b, top[pr[:, 0]]] + cen[b, top[pr[:, 1]]], dim=1)); ks += [4] * len(pr)
        nz = int((W[b] > 0).sum())
        it = W[b].topk(min(item_cand, nz)).indices
        vs.append(X[it]); ks += [5] * len(it)
        out.append(torch.cat(vs)); kind.append(torch.as_tensor(ks, device=X.device))
    C = max(len(k) for k in kind)
    V = torch.zeros(B, C, d, device=X.device)
    K = torch.full((B, C), -1, dtype=torch.long, device=X.device)
    for b in range(B):
        V[b, :len(kind[b])] = out[b]
        K[b, :len(kind[b])] = kind[b]
    return V, K


def best_candidates(W: torch.Tensor, X: torch.Tensor, V: torch.Tensor, K: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Точный R каждого кандидата (B, C); пустые — −1."""
    B, C, _ = V.shape
    R = torch.full((B, C), -1.0, device=X.device)
    for b in range(B):
        for s in range(0, C, chunk):
            v = V[b:b + 1, s:s + chunk]
            R[b, s:s + chunk] = R_full(W[b:b + 1], X, v)[0]
    return R.masked_fill(K < 0, -1.0)


def refine(W: torch.Tensor, X: torch.Tensor, V0: torch.Tensor, a) -> tuple[torch.Tensor, torch.Tensor]:
    """Подъём по гладкой замене R от стартов V0 (B, S, d) → (лучший точный R (B,), лучший v (B, d))."""
    B, S, d = V0.shape
    V = F.normalize(V0, dim=2).clone().requires_grad_(True)
    opt = torch.optim.Adam([V], lr=a.lr_opt)
    with torch.no_grad():
        R = R_full(W, X, V)
        best_R, j = R.max(1)
        best_V = V[torch.arange(B), j].clone()
    for step in range(a.opt_steps + 1):
        if step % a.every == 0 or step == a.opt_steps:
            with torch.no_grad():
                Vn = F.normalize(V, dim=2)
                if step:
                    R = R_full(W, X, Vn)
                    r, j = R.max(1)
                    better = r > best_R
                    best_R = torch.where(better, r, best_R)
                    best_V[better] = Vn[torch.arange(B), j][better]
                if step == a.opt_steps:
                    break
                near = torch.einsum('bsd,nd->bsn', Vn, X).topk(a.pool_s, 2).indices.flatten(1)
                pool = torch.cat([W.topk(a.pool_p, 1).indices, near], 1).sort(1).values
                valid = torch.ones_like(pool, dtype=torch.bool)
                valid[:, 1:] = pool[:, 1:] != pool[:, :-1]                                 # без повторов
                Xp = X[pool]                                                               # (B, P, d)
                pw = W.gather(1, pool) * valid
        tau = a.tau0 * (a.tau1 / a.tau0) ** (step / max(a.opt_steps - 1, 1))
        s = torch.einsum('bsd,bpd->bsp', F.normalize(V, dim=2), Xp).masked_fill(~valid[:, None, :], float('-inf'))
        top = s.topk(K_TOP + 1, 2).values
        theta = (top[..., K_TOP - 1] + top[..., K_TOP]) / 2
        obj = (pw[:, None, :] * torch.sigmoid((s - theta[..., None]) / tau)).sum(2)
        opt.zero_grad()
        (-obj.sum()).backward()
        opt.step()
    return best_R, best_V


def displacers(W: torch.Tensor, X: torch.Tensor, vs: dict, wt: torch.Tensor, cen: torch.Tensor, cap: int) -> list[dict]:
    """Состав первых min(50, |supp p|) мест выдачи каждого вектора из vs ({имя: (B, d)}) и доля книг «из середины».

    Книга «главная», если p_i не ниже 50-й по величине вероятности (с ничьими их может быть больше 50), «хвост» — если
    0 < p_i ниже неё, «чужая» — p_i = 0. Книга «из середины», если из центров интересов и середин их пар (среди cap самых
    весомых интересов пользователя) к ней ближе всего середина пары. Контроль — та же доля у главных книг самого p
    (все, не только попавшие в выдачу)."""
    out = []
    for b in range(W.shape[0]):
        p = W[b]
        thr = p.topk(K_TOP).values[-1].clamp_min(1e-12)
        ids = wt[b].nonzero().squeeze(1)
        ids = ids[wt[b, ids].argsort(descending=True)][:cap]
        c = cen[b, ids]
        if len(ids) >= 2:
            pr = torch.as_tensor(list(itertools.combinations(range(len(ids)), 2)), device=X.device)
            m = F.normalize(c[pr[:, 0]] + c[pr[:, 1]], dim=1)
            middle = lambda e: (e @ m.T).max(1).values > (e @ c.T).max(1).values
        else:
            middle = lambda e: torch.zeros(len(e), dtype=torch.bool, device=X.device)
        main_set = (p >= thr).nonzero().squeeze(1)
        row = {'интересов': len(ids), 'главные книги p': len(main_set), 'главные p из середины': int(middle(X[main_set]).sum())}
        L = min(K_TOP, int((p > 0).sum()))                                              # дальше — неизбежная добивка
        for name, v in vs.items():
            top = (X @ v[b]).topk(L).indices
            pt = p[top]
            for kind, sel in (('главные', pt >= thr), ('хвост', (pt > 0) & (pt < thr)), ('чужие', pt == 0)):
                row[f'{name}: {kind}'] = int(sel.sum())
                row[f'{name}: {kind} из середины'] = int(middle(X[top[sel]]).sum()) if sel.any() else 0
        out.append(row)
    return out


ZONES = (25, 50, 100)


def components(W: torch.Tensor, truth: str, targets: list, nbr, pos, r: int, lab_int, mass: float):
    """Составляющие p по интересам → (строки CE (R, N), их пользователь (R,)), (интересы-центры: пользователь, номер).

    own — интерес = r-окрестность ответа, составляющая = равномерное распределение на ней (смесь ровно из них);
    knn — интерес = кластер k-means ∩ supp p, составляющая = p внутри кластера, перенормированная; CE — для самых весомых
    интересов, вместе дающих долю mass массы p, остальные (мелкие) — центр интереса."""
    rows, owner, cen_ids = [], [], []
    for b in range(W.shape[0]):
        if truth == 'own':
            for x in targets[b]:
                w = torch.zeros(W.shape[1], device=W.device)
                w[nbr[pos[int(x)], :r]] = 1.0 / r
                rows.append(w); owner.append(b)
        else:
            nz = W[b].nonzero().squeeze(1)
            lab = lab_int[nz]
            wt = torch.zeros(int(lab_int.max()) + 1, device=W.device).index_add_(0, lab, W[b, nz])
            order = wt.argsort(descending=True)
            order = order[wt[order] > 0]
            cum = wt[order].cumsum(0) / wt.sum()
            n_ce = int((cum < mass).sum()) + 1                                           # включая пересекающий порог
            for j in order[:n_ce].tolist():
                w = torch.zeros(W.shape[1], device=W.device)
                sel = nz[lab == j]
                w[sel] = W[b, sel] / W[b, sel].sum()
                rows.append(w); owner.append(b)
            cen_ids += [(b, j) for j in order[n_ce:].tolist()]
    return torch.stack(rows), torch.as_tensor(owner, device=W.device), cen_ids


def mixing(W: torch.Tensor, X: torch.Tensor, Wc: torch.Tensor, owner: torch.Tensor, cen_ids: list, cen: torch.Tensor,
           vs: dict, a) -> list[dict]:
    """Чужие книги (p = 0) в первых min(50, |supp p|) местах выдачи каждого вектора из vs: «от смешения» — если ни в одной
    зоне интереса (первые Z книг выдачи v_j; v_j — CE по составляющей интереса, у мелких интересов knn — его центр)."""
    B, N = W.shape
    Vj = torch.cat([fit_ce(X, Wc[s:s + a.mix_chunk], F.normalize(Wc[s:s + a.mix_chunk] @ X, dim=1), None, a.steps, a.lr)
                    for s in range(0, len(Wc), a.mix_chunk)])
    own = owner
    if cen_ids:
        Vj = torch.cat([Vj, torch.stack([cen[b, j] for b, j in cen_ids])])
        own = torch.cat([owner, torch.as_tensor([b for b, _ in cen_ids], device=W.device)])
    with torch.no_grad():
        zt = torch.cat([(Vj[s:s + 1024] @ X.T).topk(max(ZONES), 1).indices for s in range(0, len(Vj), 1024)])
        out = []
        for b in range(B):
            z = zt[own == b]
            masks = {}
            for Z in ZONES:
                m = torch.zeros(N, dtype=torch.bool, device=W.device)
                m[z[:, :Z].reshape(-1)] = True
                masks[Z] = m
            p = W[b]
            L = min(K_TOP, int((p > 0).sum()))
            row = {'интересов (CE)': int((owner == b).sum()), 'интересов (центр)': int((own == b).sum() - (owner == b).sum()),
                   **{f'зона {Z}: книг': int(masks[Z].sum()) for Z in ZONES}}
            for name, v in vs.items():
                top = (X @ v[b]).topk(L).indices
                foreign = top[p[top] == 0]
                row[f'{name}: чужие'] = len(foreign)
                for Z in ZONES:
                    row[f'{name}: от смешения (зона {Z})'] = int((~masks[Z][foreign]).sum())
            out.append(row)
    return out


def report_mixing(df: pd.DataFrame, params: list[str], truth: str) -> None:
    """Число чужих книг и доля «от смешения» (по сумме книг) у v_CE и лучшего v; размер объединения зон."""
    def table(x: pd.DataFrame) -> pd.DataFrame:
        g = x.groupby(params + ['d'], sort=False)
        tab = pd.DataFrame(index=g.size().index)
        tab['интересов'] = g['интересов (CE)'].mean() + g['интересов (центр)'].mean()
        tab['зона 50: книг'] = g['зона 50: книг'].mean()
        for name in ('v_CE', 'v_max'):
            tab[f'{name} чужие'] = g[f'{name}: чужие'].mean()
            for Z in ZONES:
                tab[f'{name} смеш. %, Z={Z}'] = g[f'{name}: от смешения (зона {Z})'].sum() / g[f'{name}: чужие'].sum().clip(lower=1) * 100
            tab[f'{name} смеш. книг, Z=50'] = g[f'{name}: от смешения (зона 50)'].mean()
        return tab.sort_index(level=params + ['d'], ascending=[True] * len(params) + [False])

    print('\n=== чужие книги (p = 0) в выдаче: в среднем на пользователя; «смеш. %» — доля чужих, не входящих ни в одну зону '
          'интереса (первые Z книг выдачи вектора одного интереса)')
    if truth == 'own':
        for name, sub in (('|F| = 1 — проверка: v_CE от смешения должно быть 0', df[df['|F|'] == 1]), ('|F| ≥ 2', df[df['|F|'] >= 2])):
            print(f'--- {name} ({sub["польз."].nunique()} польз.)')
            print(table(sub).round(1).to_string())
    else:
        print(table(df).round(1).to_string())


def report_displacers(df: pd.DataFrame, params: list[str]) -> None:
    """Средний состав top-50 и доли «из середины» (по сумме книг) у v_CE и лучшего v."""
    g = df.groupby(params + ['d'], sort=False)
    tab = pd.DataFrame(index=g.size().index)
    for name in ('v_CE', 'v_max'):
        for kind in ('главные', 'хвост', 'чужие'):
            tab[f'{name} {kind}'] = g[f'{name}: {kind}'].mean()
        for kind in ('хвост', 'чужие'):
            tab[f'{name} {kind}: середина %'] = g[f'{name}: {kind} из середины'].sum() / g[f'{name}: {kind}'].sum().clip(lower=1) * 100
    tab['контроль: главные p, середина %'] = g['главные p из середины'].sum() / g['главные книги p'].sum() * 100
    tab = tab.sort_index(level=params + ['d'], ascending=[True] * len(params) + [False])
    print('\n=== состав top-50: книг в среднем на пользователя (главные — p не ниже 50-й вероятности, хвост — 0 < p ниже, '
          'чужие — p = 0); «середина %» — доля таких книг, ближайших к середине пары интересов')
    print(tab.round(1).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap)
    ap.set_defaults(users=1000, sasrec=[], cosmos=[], dims=[1024, 256, 64, 16])
    ap.add_argument('--truth', choices=['own', 'knn'], required=True)
    ap.add_argument('--rs', type=int, nargs='+', help='по умолчанию 5 25 100 500 (own) или 1 5 25 (knn)')
    ap.add_argument('--ks', type=int, nargs='+', default=[50, 200], help='число соседей (knn)')
    ap.add_argument('--source', choices=['val', 'last5'], default='val')
    ap.add_argument('--sim-k', type=int, default=500)
    ap.add_argument('--interest-k', type=int, default=200)
    ap.add_argument('--pair-top', type=int, default=12, help='середины пар среди стольких самых весомых интересов')
    ap.add_argument('--item-cand', type=int, default=256, help='книг-кандидатов (самые вероятные)')
    ap.add_argument('--starts', type=int, default=8, help='стартов оптимизации: v_CE + лучшие кандидаты')
    ap.add_argument('--opt-steps', type=int, default=400)
    ap.add_argument('--lr-opt', type=float, default=0.02)
    ap.add_argument('--tau0', type=float, default=0.05)
    ap.add_argument('--tau1', type=float, default=0.002)
    ap.add_argument('--pool-p', type=int, default=1024)
    ap.add_argument('--pool-s', type=int, default=256)
    ap.add_argument('--every', type=int, default=20)
    ap.add_argument('--displacers', action='store_true', help='состав top-50 у v_CE и лучшего v, доля «из середины»')
    ap.add_argument('--mid-cap', type=int, default=30, help='«середина» — среди пар стольких самых весомых интересов')
    ap.add_argument('--mixing', action='store_true',
                    help='чужие книги «от смешения»: не входят ни в одну зону интереса (выдачу вектора одного интереса)')
    ap.add_argument('--mix-mass', type=float, default=0.9, help='knn: CE для интересов, дающих эту долю массы, у остальных — центр')
    ap.add_argument('--mix-chunk', type=int, default=256, help='строк в одной оптимизации CE интересов')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    rs = args.rs or ([5, 25, 100, 500] if args.truth == 'own' else [1, 5, 25])
    grid = [{'r': r} for r in rs] if args.truth == 'own' else [{'k': k, 'r': r} for k in args.ks for r in rs]

    T = [np.asarray(t) for t in pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')['targets']]
    rng = np.random.default_rng(args.seed)
    users = np.sort(rng.choice(len(T), min(args.users, len(T)), replace=False))
    S = Setup(args, users)
    torch.manual_seed(args.seed)

    if args.truth == 'own':
        nbr, pos = S.neighbours(np.unique(np.concatenate([S.T[u] for u in users])), max(rs))
    else:
        src = S.T if args.source == 'val' else [np.asarray(s)[-5:] for s in S.seqs]
        lab_sim = np.load(ROOT / f'checkpoints/books_kmeans_c{args.sim_k}.npy')
        Hv = torch.as_tensor(history_vectors(S.seqs, lab_sim, args.sim_k), device=S.dev)
        kmax = max(args.ks)
        ut = torch.as_tensor(users, device=S.dev)
        sim = Hv[ut] @ Hv.T
        sim[torch.arange(len(ut), device=S.dev), ut] = -2                              # без самого себя
        knn = sim.topk(kmax, 1).indices.cpu().numpy()
        del sim
        nbr, pos = S.neighbours(np.unique(np.concatenate([src[n] for n in np.unique(knn)])), max(rs))
        lab_int = torch.as_tensor(np.load(ROOT / f'checkpoints/books_kmeans_c{args.interest_k}.npy'), device=S.dev)

    rows, t0 = [], time.time()
    for s in range(0, len(users), args.bs):
        sl = np.arange(s, min(s + args.bs, len(users)))
        ub = users[sl]
        targets = [S.T[u] for u in ub]
        for g in grid:
            r = g['r']
            W = build_w(nbr, pos, targets, r, S.N) if args.truth == 'own' else \
                build_p(knn[sl, :g['k']], src, nbr, pos, r, S.N, S.dev)
            vstar = W.topk(K_TOP, 1).values.sum(1)
            W50 = torch.zeros_like(W).scatter_(1, W.topk(K_TOP, 1).indices, W.topk(K_TOP, 1).values)
            W50 = W50 / W50.sum(1, keepdim=True)
            if args.mixing:
                Wc, owner, cen_ids = components(W, args.truth, targets, nbr, pos, r,
                                                lab_int if args.truth == 'knn' else None, args.mix_mass)
            for d, X in S.X.items():
                if args.truth == 'own':
                    fmax = max(len(t) for t in targets)
                    wt = torch.zeros(len(ub), fmax, device=S.dev)
                    cen = torch.zeros(len(ub), fmax, d, device=S.dev)
                    for b, t in enumerate(targets):
                        wt[b, :len(t)] = 1.0 / len(t)
                        cen[b, :len(t)] = F.normalize(X[nbr[[pos[int(x)] for x in t], :r]].mean(1), dim=1)
                else:
                    wt, cen = interests(W, X, lab_int, args.interest_k)
                v_ce = fit_ce(X, W, F.normalize(W @ X, dim=1), None, args.steps, args.lr)
                v_tr = fit_ce(X, W50, F.normalize(W50 @ X, dim=1), None, args.steps, args.lr)
                with torch.no_grad():
                    Rf = lambda top: W.gather(1, top).sum(1)
                    r_ce = Rf((v_ce @ X.T).topk(K_TOP, 1).indices)
                    smp = torch.multinomial(W, args.ideal_samples, replacement=True)
                    r_smp = torch.stack([Rf((X[smp[:, j]] @ X.T).topk(K_TOP, 1).indices)
                                         for j in range(args.ideal_samples)]).mean(0)
                    r_cen = torch.zeros(len(ub), device=S.dev)
                    for b in range(len(ub)):
                        ids = wt[b].nonzero().squeeze(1)
                        tc = (cen[b, ids] @ X.T).topk(K_TOP, 1).indices
                        r_cen[b] = (W[b][tc].sum(1) * wt[b, ids]).sum()
                    Vc, Kc = candidates(W, X, v_ce, v_tr, wt, cen, args.pair_top, args.item_cand)
                    Rc = best_candidates(W, X, Vc, Kc)
                    Rc[:, 0] = r_ce                                                      # v_CE — тот же, без расхождений
                    r_cand, j_cand = Rc.max(1)
                    kind_cand = Kc.gather(1, j_cand[:, None]).squeeze(1)
                    order = Rc[:, 1:].argsort(1, descending=True)[:, :args.starts - 1] + 1
                    V0 = torch.cat([Vc[:, :1], Vc.gather(1, order[..., None].expand(-1, -1, d))], 1)
                r_max, v_max = refine(W, X, V0, args)                                    # старты включают лучшего кандидата
                with torch.no_grad():
                    disp = displacers(W, X, {'v_CE': v_ce, 'v_max': v_max}, wt, cen, args.mid_cap) if args.displacers \
                        else [{}] * len(ub)
                mix = mixing(W, X, Wc, owner, cen_ids, cen, {'v_CE': v_ce, 'v_max': v_max}, args) if args.mixing \
                    else [{}] * len(ub)
                for b in range(len(ub)):
                    rows.append({**g, 'd': d, 'польз.': int(ub[b]), '|F|': len(targets[b]), 'V*': vstar[b].item(),
                                 'R(v_CE)': r_ce[b].item(), 'R_max': r_max[b].item(), 'R лучшего кандидата': r_cand[b].item(),
                                 'лучший кандидат': KINDS[int(kind_cand[b])], 'E R(сэмпл)': r_smp[b].item(),
                                 'E R(центры)': r_cen[b].item(), **disp[b], **mix[b]})
        print(f'  {sl[-1] + 1:,}/{len(users):,}  {time.time() - t0:.0f} с', flush=True)

    df = pd.DataFrame(rows)
    out = args.out or ROOT / f'checkpoints/books_best_vector_{args.truth}.csv'
    df.to_csv(out, index=False)
    bad = df['R_max'] > df['V*'] + 1e-5
    assert not bad.any(), f'R_max > V* у {bad.sum()} строк — ошибка'
    assert (df['R_max'] + 1e-6 >= df['R лучшего кандидата']).all(), 'оптимизация потеряла лучшего кандидата'
    report(df, list(grid[0]))
    if args.displacers:
        report_displacers(df, list(grid[0]))
    if args.mixing:
        report_mixing(df, list(grid[0]), args.truth)
    print(f'→ {out}')


def report(df: pd.DataFrame, params: list[str]) -> None:
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    eps = 1e-3                                                                           # 0,1 % V*
    x = df.copy()
    for c in ('R(v_CE)', 'R_max', 'R лучшего кандидата', 'E R(сэмпл)', 'E R(центры)'):
        x[c] = x[c] / x['V*'] * 100
    x['R_max > v_CE'] = (x['R_max'] > x['R(v_CE)'] + eps * 100) * 100
    x['сэмпл > v_CE'] = (x['E R(сэмпл)'] > x['R(v_CE)'] + eps * 100) * 100
    x['центры > v_CE'] = (x['E R(центры)'] > x['R(v_CE)'] + eps * 100) * 100
    x['v_CE = V*'] = (x['R(v_CE)'] > 100 - eps * 100) * 100
    cols = ['R(v_CE)', 'R лучшего кандидата', 'R_max', 'E R(сэмпл)', 'E R(центры)',
            'v_CE = V*', 'R_max > v_CE', 'сэмпл > v_CE', 'центры > v_CE']
    for name, sub in (('все пользователи', x), ('|F| ≥ 2', x[x['|F|'] >= 2])):
        tab = sub.groupby(params + ['d'], sort=False)[cols].mean()
        tab.insert(0, 'V*, %', sub.groupby(params + ['d'], sort=False)['V*'].mean() * 100)
        tab = tab.sort_index(level=params + ['d'], ascending=[True] * len(params) + [False])
        print(f'\n=== {name} ({sub["польз."].nunique()} польз.): R — % от V*; последние 4 столбца — % пользователей')
        print(tab.round(1).to_string())
    win = x[x['R_max'] > x['R(v_CE)'] + eps * 100]
    if len(win):
        print('\nкакой кандидат лучший там, где R_max > v_CE (% случаев):')
        print((win.groupby(params + ['d'])['лучший кандидат'].value_counts(normalize=True) * 100).round(0).unstack().fillna(0).to_string())


if __name__ == '__main__':
    main()
