"""
Из чего состоит проигрыш идеальной диффузии (точного сэмпла) на Books: «один интерес из многих» или «край интереса».

Для истины p(· | h) (scripts/truths.py, первые --users test) и пространства S_d:
  E R(сэмпл)  — точный сэмпл: i ~ p, выдача — 50 ближайших к eᵢ (Монте-Карло, --samples на пользователя);
  E R(центры) — сэмплер центров: интерес j ~ его масса w_j, выдача — 50 ближайших к центру c_j (ожидание точно, по
                интересам, дающим долю --mass массы; остальные дают ≤ (1 − mass) · V*, это нижняя оценка);
  V* − E R(сэмпл) = [V* − E R(центры)]          — потеря от того, что сэмпл берёт один интерес;
                  + [E R(центры) − E R(сэмпл)]   — потеря от того, что внутри интереса сэмпл выпал не в центр.
Интересы (разложение от них зависит): кластеры k-means --interest-ks (по полному каталогу, у учителя — среди тёплых);
у own ещё «родные» интересы — r-окрестности ответов (сэмпл: ответ t ~ 1/|F|, книга ~ равномерно из N_r(t)).
Центр интереса — p-взвешенное нормированное среднее его книг в S_d.

Диагностика края — по каждому сэмплу: R его выдачи и R выдачи центра его интереса (оба / V*), «положение» книги
z = cos(eᵢ, c_j) / (p-взвешенный средний cos книг интереса j к c_j): z < 1 — дальше от центра, чем типичная книга
интереса; и главная ли книга (p не ниже 50-й вероятности). Отчёт — по пятым долям z.

Разложение зависит от того, что считать интересом (чем мельче интересы, тем меньше «край»). Не зависит —
сэмпл из заострённого p^α (--alphas): α = 1 — точный сэмпл, α > 1 — смещён к книгам с высоким p («область высокой
плотности»), α = ∞ — самая вероятная книга.

Выход: checkpoints/books_truth/sample_loss_<истина>_test<N>.csv (по пользователям), _tempered.csv (p^α) и
_samples.parquet (по сэмплам).

    python scripts/books_sample_loss.py --truth own
    python scripts/books_sample_loss.py --truth knn
    python scripts/books_sample_loss.py --truth teacher        # нужен checkpoints/books_truth/teacher_p.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from truth_tables import K_TOP, ROOT, Setup, common_args
from truths import Truth, catalog_items, test_users, truth_args
from val_ce_vs_sample_knn import interests

F = torch.nn.functional


@torch.no_grad()
def topR(W: torch.Tensor, X: torch.Tensor, V: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """W (N,) — p одного пользователя, V (m, d) — запросы → R (m,)."""
    out = []
    for s in range(0, len(V), chunk):
        out.append(W[(V[s:s + chunk] @ X.T).topk(K_TOP, 1).indices].sum(1))
    return torch.cat(out) if out else torch.zeros(0, device=X.device)


@torch.no_grad()
def one_user(p: torch.Tensor, X: torch.Tensor, lab: torch.Tensor | None, members: torch.Tensor | None, S: int,
             mass: float, gen):
    """Один пользователь, одно определение интересов: lab (N,) — кластер книги, или members (|F|, r) — книги «родных»
    интересов own (окрестности ответов, веса 1/|F|). → (E R сэмпл, E R центры, (S, 4): R_i, R_c, z, главная).
    Типичный косинус книги интереса к его центру: Σ_j p_i cos(e_i, c_j) / w_j = ‖Σ_j p_i e_i‖ / w_j."""
    dev = p.device
    thr = p.topk(K_TOP).values[-1]
    if members is None:                                                           # интересы — кластеры k-means
        nz = p.nonzero().squeeze(1)
        ids, inv = lab[nz].unique(return_inverse=True)
        w = torch.zeros(len(ids), device=dev).index_add_(0, inv, p[nz])
        s = torch.zeros(len(ids), X.shape[1], device=dev).index_add_(0, inv, p[nz, None] * X[nz])
        smp = torch.multinomial(p, S, replacement=True, generator=gen)            # книги ~ p
        j_of = torch.full((p.shape[0],), -1, dtype=torch.long, device=dev)
        j_of[nz] = inv
        js = j_of[smp]
        typ = s.norm(dim=1) / w
    else:                                                                          # own: ответ ~ 1/|F|, книга ~ N_r(t)
        m, r = members.shape
        w = torch.full((m,), 1.0 / m, device=dev)
        s = X[members].sum(1)
        js = torch.randint(m, (S,), generator=gen, device=dev)
        smp = members[js, torch.randint(r, (S,), generator=gen, device=dev)]
        typ = s.norm(dim=1) / r
    cen = F.normalize(s, dim=1)
    order = w.argsort(descending=True)                                             # центры — интересы с долей mass массы
    keep = order[:int((w[order].cumsum(0) < mass * w.sum()).sum()) + 1]
    need = torch.unique(torch.cat([keep, js]))
    Rc = torch.zeros(len(w), device=dev)
    Rc[need] = topR(p, X, cen[need])
    e_cent = (w[keep] * Rc[keep]).sum() / w.sum()
    Ri = topR(p, X, X[smp])
    z = (X[smp] * cen[js]).sum(1) / typ[js]
    return Ri.mean(), e_cent, torch.stack([Ri, Rc[js], z, (p[smp] >= thr).float()], 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap)
    ap.set_defaults(users=1000, sasrec=[], cosmos=[], dims=[1024, 64])
    truth_args(ap)
    ap.add_argument('--interest-ks', type=int, nargs='+', default=[50, 200, 2000], help='кластеров k-means — интересы')
    ap.add_argument('--mass', type=float, default=0.999, help='центры — по интересам с этой долей массы')
    ap.add_argument('--alphas', type=float, nargs='+', default=[1, 2, 4, 0],
                    help='сэмпл из p^α (1 — точный сэмпл; 0 — α = ∞, самая вероятная книга)')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    args.samples = max(args.samples, 50)

    users = test_users(args.users)
    items = catalog_items(args.truth)
    S = Setup(args, users, items)
    truth = Truth(args, S, users, items)
    gen = torch.Generator(device=S.dev).manual_seed(args.seed)
    labs = {f'k-means {k}': torch.as_tensor(np.load(ROOT / f'checkpoints/books_kmeans_c{k}.npy')
                                            [items if items is not None else slice(None)], device=S.dev)
            for k in args.interest_ks}
    defs = (['родные'] if args.truth == 'own' else []) + list(labs)
    print(f'{args.truth}: пользователей {len(users):,}, каталог {S.N:,}, интересы {defs}, d {list(S.X)}', flush=True)

    rows, samp, meta, tempered, t0 = [], [], [], [], time.time()
    for s in range(0, len(users), args.bs):
        sl = np.arange(s, min(s + args.bs, len(users)))
        for g in truth.grid:
            W = truth.p(sl, g)
            vstar = W.topk(K_TOP, 1).values.sum(1)
            for d, X in S.X.items():
                for b, u in enumerate(truth.users[sl]):                         # сэмпл из заострённого p^α
                    v = vstar[b].item()
                    row = {**g, 'd': d, 'интересы': 'p^α (не зависит от интересов)', 'польз.': int(u), 'V*': v}
                    for a in args.alphas:
                        if a == 0:                                               # α = ∞: самая вероятная книга
                            row['E R(p^∞)'] = topR(W[b], X, X[W[b].argmax()][None]).item()
                        else:
                            pa = W[b] ** a
                            smp = torch.multinomial(pa / pa.sum(), args.samples, replacement=True, generator=gen)
                            row[f'E R(p^{a:g})'] = topR(W[b], X, X[smp]).mean().item()
                    tempered.append(row)
                for name in defs:
                    for b, u in enumerate(truth.users[sl]):
                        members = truth.nbr[[truth.pos[int(t)] for t in S.T[u]], :g['r']] if name == 'родные' else None
                        es, ec, rr = one_user(W[b], X, labs.get(name), members, args.samples, args.mass, gen)
                        v = vstar[b].item()
                        rows.append({**g, 'd': d, 'интересы': name, 'польз.': int(u), 'V*': v,
                                     'E R(сэмпл)': es.item(), 'E R(центры)': ec.item()})
                        rr = rr.cpu().numpy()
                        samp.append(np.column_stack([rr[:, 0] / v, rr[:, 1] / v, rr[:, 2], rr[:, 3]]))
                        meta.append((*g.values(), d, name, int(u), len(rr)))
        print(f'  {sl[-1] + 1:,}/{len(users):,}  {time.time() - t0:.0f} с', flush=True)

    df = pd.DataFrame(rows)
    out = args.out or ROOT / f'checkpoints/books_truth/sample_loss_{args.truth}_test{len(users)}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    tp = pd.DataFrame(tempered)
    tp.to_csv(out.with_name(out.stem + '_tempered.csv'), index=False)
    params = list(truth.grid[0])
    tt = tp.groupby(params + ['d'], sort=False)[[c for c in tp.columns if c.startswith('E R(p^')]].apply(
        lambda x: (x.div(tp.loc[x.index, 'V*'], axis=0) * 100).mean())
    print('\n=== Сэмпл из заострённого p^α, % от V* (α = 1 — точный сэмпл, ∞ — самая вероятная книга)')
    print(tt.round(1).to_string())
    keys = list(truth.grid[0]) + ['d', 'интересы', 'польз.']
    rep = np.concatenate([[m[-1]] for m in meta])
    sp = pd.DataFrame(np.repeat(np.array([m[:-1] for m in meta], dtype=object), rep, axis=0), columns=keys)
    sp[['R_i/V*', 'R_центра/V*', 'z', 'главная']] = np.concatenate(samp)
    sp['d'] = sp['d'].astype(int)
    sp.to_parquet(out.with_name(out.stem + '_samples.parquet'), index=False)
    report(df, sp, list(truth.grid[0]))
    print(f'→ {out} (+ _samples.parquet)')


def report(df: pd.DataFrame, sp: pd.DataFrame, params: list[str]) -> None:
    pd.set_option('display.width', 250)
    x = df.copy()
    x['сэмпл'] = x['E R(сэмпл)'] / x['V*'] * 100
    x['центры'] = x['E R(центры)'] / x['V*'] * 100
    x['потеря: один интерес'] = 100 - x['центры']
    x['потеря: край'] = x['центры'] - x['сэмпл']
    keys = params + ['d', 'интересы']
    tab = x.groupby(keys, sort=False)[['сэмпл', 'центры', 'потеря: один интерес', 'потеря: край']].mean()
    print('\n=== Разложение потери точного сэмпла, пункты % от V*: 100 − сэмпл = (100 − центры) [один интерес] + '
          '(центры − сэмпл) [край]')
    print(tab.round(1).to_string())

    sp = sp.copy()
    sp['пятая z'] = sp.groupby(keys)['z'].transform(lambda z: pd.qcut(z.rank(method='first'), 5, labels=False) + 1)
    sp['R_i'] = sp['R_i/V*'] * 100
    sp['R_центра'] = sp['R_центра/V*'] * 100
    cur = sp.groupby(keys + ['пятая z']).agg(z=('z', 'mean'), R_i=('R_i', 'mean'), R_центра=('R_центра', 'mean'),
                                                         главных=('главная', 'mean'))
    cur['главных'] *= 100
    cur['край: R_центра − R_i'] = cur['R_центра'] - cur['R_i']
    print('\n=== Сэмплы по пятым долям положения z (1 — ближе всего к краю интереса, 5 — к центру): R выдачи сэмпла и '
          'центра его интереса, % от V*; доля главных книг (p не ниже 50-й), %')
    print(cur.round(2).to_string())


if __name__ == '__main__':
    main()
