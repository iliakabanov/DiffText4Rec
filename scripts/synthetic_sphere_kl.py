"""
KL до истинного распределения следующей книги на синтетике «сфера» (scripts/make_synthetic_sphere.py; docs 3.5).

Истина для истории h (20 книг) — апостериорная смесь групп: p(· | h) = Σ_g P(g | h) p(· | g), P(g | h) ∝ Π_t p(h_t | g)
(группы равновероятны). Для каждого пользователя test (первые --users) считается KL(p(· | h) ‖ q) по всему каталогу:
    SASRec      — softmax логитов при τ = 1 (своя температура) и при τ*, подобранном на val (--calib-users) по KL до истины;
    пол softmax — inf_v KL(p(· | h) ‖ softmax(⟨v, e⟩)) по v ∈ ℝ^d (батчевый Ньютон): лучшее, что может SASRec;
    COSMOS      — частоты K сэмплов (полная цепочка; при --onestep ещё и шаг из шума), округление к ближайшей книге,
                  сглаживание (N_i + α) / (K + α·N); α подбирается на val по KL до истины. Кривая по K — подвыборкой без
                  возвращения из --K-max сэмплов (многомерное гипергеометрическое: то же, что заново K сэмплов).
Ещё: масса истины на книгах без сэмплов, Recall@50 по ответам test (top-50 по q; у частот ничьи случайно) и у оракула
(top-50 истины); F_round групп из groups_meta.df — для сравнения с разрывом. Сводка по семействам и бутстреп-интервал
разности KL(SASRec) − KL(COSMOS) по пользователям.

    python scripts/synthetic_sphere_kl.py --sasrec configs/synthetic_sphere/sasrec_d3.yaml:best.pt \\
        --cosmos configs/synthetic_sphere/cosmos_d3.yaml:latest.pt

Выход: <data_dir>/kl_test<N>.csv (по пользователям) и сводка в stdout.
"""
from __future__ import annotations

import argparse
import math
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

TAUS = np.exp(np.linspace(np.log(0.25), np.log(4.0), 41))
ALPHAS = (1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0)


def kl_rows(P: torch.Tensor, logQ: torch.Tensor) -> torch.Tensor:
    """KL(P_b ‖ Q_b) по строкам; P (B, N) с нулями, logQ (B, N) конечен."""
    lp = torch.where(P > 0, P.clamp(min=1e-300).log(), torch.zeros_like(P))
    return (P * (lp - logQ)).sum(1)


def truth(hist: torch.Tensor, logP: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """Апостериорная смесь групп: (B, L) истории → (B, N)."""
    ll = logP[:, hist].sum(-1).T                                                  # (B, G)
    return torch.softmax(ll, 1) @ P


def softmax_floor(Pt: torch.Tensor, E: torch.Tensor, iters: int = 200) -> torch.Tensor:
    """inf_v KL(Pt_b ‖ softmax(E v)) батчевым Ньютоном с дроблением шага; E (N, d) единичные, в float64."""
    Ed, Pd = E.double(), Pt.double()
    B, d = Pd.shape[0], Ed.shape[1]
    v = torch.zeros(B, d, dtype=torch.float64, device=E.device)
    mean_p = Pd @ Ed                                                              # (B, d)
    obj = lambda v: torch.logsumexp(v @ Ed.T, 1) - (mean_p * v).sum(1)            # = KL − (−H(p))
    f = obj(v)
    step = torch.ones(B, dtype=torch.float64, device=E.device)
    for _ in range(iters):
        q = torch.softmax(v @ Ed.T, 1)
        mq = q @ Ed
        g = mq - mean_p
        H = torch.einsum('bn,ni,nj->bij', q, Ed, Ed) - mq[:, :, None] * mq[:, None, :]
        H = H + 1e-9 * torch.eye(d, dtype=torch.float64, device=E.device)
        dv = torch.linalg.solve(H, g[:, :, None]).squeeze(-1)
        cand = v - step[:, None] * dv
        fc = obj(cand)
        ok = fc <= f
        v = torch.where(ok[:, None], cand, v)
        f = torch.where(ok, fc, f)
        step = torch.where(ok, torch.clamp(step * 2, max=1.0), step / 2)
    lq = torch.log_softmax(v @ Ed.T, 1)
    return kl_rows(Pd, lq).float()


def recall50(top: torch.Tensor, tg: torch.Tensor) -> torch.Tensor:
    ok = tg >= 0
    hits = (top[:, :, None] == tg[:, None, :]).any(1) & ok
    return hits.sum(1).float() / ok.sum(1).clamp(min=1)


@torch.no_grad()
def sample_counts(model, h, m, K: int, chunk: int, onestep: bool, steps: int) -> torch.Tensor:
    """(B, N) счётчики ближайших книг для K сэмплов на пользователя."""
    B, N = h.shape[0], model.items.table.shape[0]
    items = model.items.table.float()
    C = torch.zeros(B, N, device=h.device)
    for s0 in range(0, K, chunk):
        n = min(chunk, K - s0)
        if onestep:
            X = one_step(model, h, m, True, n).float()                            # (B·n, D) по пользователям
            ui = torch.arange(B, device=h.device).repeat_interleave(n)
        else:
            X = model.sample_many(h, m, n, steps).float().reshape(-1, items.shape[1])   # (n·B, D)
            ui = torch.arange(B, device=h.device).repeat(n)
        for r0 in range(0, len(X), 8192):
            nb = (X[r0:r0 + 8192] @ items.T).argmax(1)
            C.index_put_((ui[r0:r0 + 8192], nb), torch.ones(len(nb), device=h.device), accumulate=True)
    return C


@torch.no_grad()
def ideal_counts(Pt: torch.Tensor, E: torch.Tensor, ac_all: torch.Tensor, steps: int, K: int,
                 chunk: int = 5000) -> torch.Tensor:
    """
    Идеальная диффузия: тот же ancestral DDPM (processes.DDPM.sample: сетка из steps шагов по T, те же коэффициенты),
    но вместо сети — точный денойзер для данных «книга ∼ Pt_b»: x̂_0 = Σ_i π_i e_i,
    π_i ∝ Pt_b(i) · exp(√ᾱ_t ⟨x_t, e_i⟩ / (1 − ᾱ_t)) (нормы книг равны, ‖e_i‖² сокращается). E (N, d) — книги на сфере
    радиуса √d в своём d-мерном подпространстве: шум вне него на x̂_0 и на округление не влияет.
    Pt (B, N) → счётчики ближайших книг (B, N) для K сэмплов на строку.
    """
    dev = E.device
    T = len(ac_all)
    S = torch.unique(torch.linspace(0, T - 1, min(steps, T), device=dev).round().long())
    ac = ac_all.to(dev)[S]
    ac_prev = torch.cat([ac.new_ones(1), ac[:-1]])
    betas = 1.0 - ac / ac_prev
    coef_x0 = ac_prev.sqrt() * betas / (1.0 - ac)
    coef_xt = (1.0 - betas).sqrt() * (1.0 - ac_prev) / (1.0 - ac)
    sigma = ((1.0 - ac_prev) / (1.0 - ac) * betas).clamp(min=1e-20).sqrt()
    C = torch.zeros(Pt.shape, device=dev)
    for b in range(Pt.shape[0]):
        p = Pt[b].to(dev)
        sup = (p > 0).nonzero().squeeze(1)
        Es, lp = E[sup], p[sup].log()
        for s0 in range(0, K, chunk):
            n = min(chunk, K - s0)
            x = torch.randn(n, E.shape[1], device=dev)
            for i in reversed(range(len(S))):
                logits = lp + (ac[i].sqrt() / (1.0 - ac[i])) * (x @ Es.T)
                x0 = torch.softmax(logits, 1) @ Es
                x = coef_x0[i] * x0 + coef_xt[i] * x
                if i > 0:
                    x = x + sigma[i] * torch.randn_like(x)
            for r0 in range(0, n, 2048):
                nb = (x[r0:r0 + 2048] @ E.T).argmax(1)
                C[b].index_add_(0, nb, torch.ones(len(nb), device=dev))
    return C


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=ROOT / 'data/processed/synthetic_sphere_d3')
    ap.add_argument('--sasrec', help='конфиг[:чекпойнт]')
    ap.add_argument('--cosmos', help='конфиг[:чекпойнт] (у COSMOS отчитываемся по latest.pt)')
    ap.add_argument('--onestep', action='store_true', help='ещё частоты шага из шума')
    ap.add_argument('--ideal', action='store_true',
                    help='ещё идеальная диффузия: тот же DDPM-сэмплер с точным денойзером по истине (отделяет ошибку '
                         'обучения COSMOS от ошибки оценки частот и дискретизации сэмплера)')
    ap.add_argument('--users', type=int, default=2000, help='первые N пользователей test')
    ap.add_argument('--calib-users', type=int, default=500, help='первые N пользователей val для τ* и α')
    ap.add_argument('--K-max', type=int, default=10_000)
    ap.add_argument('--K', type=int, nargs='+', default=[300, 1000, 3000, 10_000],
                    help='точки кривой (≤ K-max); K должно быть ≫ числа книг в носителе истины (1300–2600 при d = 3)')
    ap.add_argument('--chunk', type=int, default=250, help='сэмплов на пользователя за вызов')
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.chdir(ROOT)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    assert max(args.K) <= args.K_max

    D = args.data
    P = torch.as_tensor(np.load(D / 'true_p.npy'), dtype=torch.float32, device=dev)          # (G, N)
    G, N = P.shape
    logP = torch.where(P > 0, P.log(), torch.full_like(P, -1e4))                              # нули: практически −∞
    basis = np.load(D / 'basis.npy')
    emb = pd.read_pickle(D / 'item_embeddings.pickle')
    d = basis.shape[1]
    E = torch.as_tensor(np.asarray(emb) @ basis / math.sqrt(d), dtype=torch.float32, device=dev)  # (N, d) на S^{d−1}
    groups = pd.read_pickle(D / 'groups_meta.df')
    users_meta = pd.read_pickle(D / 'users_meta.df').set_index('user_id')
    # в файлах пользователи идут по группам: берём случайную подвыборку с фиксированным сидом — все семейства поровну
    pick = lambda df, n: df.iloc[np.sort(np.random.default_rng(0).permutation(len(df))[:n])].reset_index(drop=True)
    test = pick(pd.read_pickle(D / 'test_data.df'), args.users)
    val = pick(pd.read_pickle(D / 'val_data.df'), args.calib_users)
    L = int(pd.read_pickle(D / 'data_statis.df')['seq_size'].iloc[0])
    print(f'{D.name}: книг {N:,}, групп {G}, d = {d}; test {len(test):,}, val для калибровки {len(val):,}', flush=True)

    sasrec = load(args.sasrec, dev) if args.sasrec else None
    cosmos = load(args.cosmos, dev) if args.cosmos else None
    for mdl in (sasrec, cosmos):
        if mdl is not None:
            print(f'  {mdl[2]}', flush=True)
    if args.ideal:                                  # расписание и число шагов — как у COSMOS (или его дефолты)
        if cosmos is not None:
            ac_all, ideal_steps = cosmos[0].process.alphas_cumprod.float(), cosmos[1].eval.num_sample_steps
        else:
            from models.processes import DDPM
            ac_all, ideal_steps = DDPM(1000, 'linear').alphas_cumprod, 50
        E_r = E * math.sqrt(d)                      # книги на сфере радиуса √d, как в таблице моделей
        print(f'  идеальная диффузия: DDPM T = {len(ac_all)}, {ideal_steps} шагов, точный денойзер', flush=True)
    gen_np = np.random.default_rng(0)

    def run(df: pd.DataFrame, with_counts: bool):
        """По пользователям df: истина, логиты SASRec, счётчики COSMOS (цепочка / шаг из шума), ответы."""
        out = {'P': [], 'lg': [], 'cnt': [], 'cnt1': [], 'cnt_id': [], 'tg': []}
        with seeded(EVAL_SEED, dev):
            for b in batches(df, L, N, args.bs, 'targets', dev):
                h, m = b['history'], b['mask']
                Pb = truth(h, logP, P)
                out['P'].append(Pb.cpu())
                if args.ideal and with_counts:
                    out['cnt_id'].append(ideal_counts(Pb, E_r, ac_all, ideal_steps, args.K_max).cpu())
                out['tg'].append(b['targets'].cpu())
                if sasrec is not None:
                    mdl = sasrec[0]
                    out['lg'].append((mdl._ce_logits(mdl(h, m)).float() / mdl.temperature).cpu())
                if cosmos is not None and with_counts:
                    steps = cosmos[1].eval.num_sample_steps
                    out['cnt'].append(sample_counts(cosmos[0], h, m, args.K_max, args.chunk, False, steps).cpu())
                    if args.onestep:
                        out['cnt1'].append(sample_counts(cosmos[0], h, m, args.K_max, args.chunk, True, steps).cpu())
        return {k: torch.cat(v) for k, v in out.items() if v}

    def subsample(C: torch.Tensor, K: int) -> torch.Tensor:
        """Подвыборка K из K_max сэмплов без возвращения по каждой строке."""
        if K == args.K_max:
            return C
        Cn = C.numpy().astype(np.int64)
        return torch.as_tensor(np.stack([gen_np.multivariate_hypergeometric(c, K, method='marginals') for c in Cn]),
                               dtype=torch.float32)

    def freq_logq(C: torch.Tensor, K: int, alpha: float) -> torch.Tensor:
        return ((C + alpha) / (K + alpha * N)).log()

    # ---------------- калибровка на val ----------------
    calib = run(val, with_counts=True)
    tau_star, alpha_star = None, {}
    if sasrec is not None:
        kls = [float(kl_rows(calib['P'], torch.log_softmax(calib['lg'] / t, 1)).mean()) for t in TAUS]
        tau_star = float(TAUS[int(np.argmin(kls))])
        print(f'SASRec: τ* = {tau_star:.2f} по KL на val (KL при τ = 1: {kls[int(np.argmin(np.abs(TAUS - 1)))]:.3f}, '
              f'при τ*: {min(kls):.3f})', flush=True)
    names = {'cnt': 'COSMOS', 'cnt1': 'COSMOS 1 шаг', 'cnt_id': 'идеальная диффузия'}
    for key in names:
        if key in calib:
            for K in args.K:
                C = subsample(calib[key], K)
                kls = [float(kl_rows(calib['P'], freq_logq(C, K, a)).mean()) for a in ALPHAS]
                alpha_star[(key, K)] = ALPHAS[int(np.argmin(kls))]
            print(f'{names[key]}: α* по K {({K: alpha_star[(key, K)] for K in args.K})}', flush=True)

    # ---------------- test ----------------
    res = run(test, with_counts=True)
    Pt, tg = res['P'], res['tg']
    gid = users_meta.loc[test['user_id'], 'group'].to_numpy()
    gm = groups.set_index('group')
    rows = pd.DataFrame({'user_id': test['user_id'], 'group': gid, 'family': gm.loc[gid, 'family'].to_numpy()})
    for c in [c for c in gm.columns if c.startswith('F_')]:                       # полы группы пользователя
        rows[c] = gm.loc[gid, c].to_numpy()
    rows['H(p)'] = -kl_rows(Pt, torch.zeros_like(Pt)).numpy()
    rows['пол softmax'] = torch.cat([softmax_floor(Pt[s:s + 256].to(dev), E).cpu()
                                     for s in range(0, len(Pt), 256)]).numpy()
    rows['R@50 оракул'] = recall50(Pt.topk(50, 1).indices, tg).numpy()
    tie = lambda shape: torch.rand(shape, generator=torch.Generator().manual_seed(0)) * 1e-3
    if sasrec is not None:
        for name, t in (('SASRec τ=1', 1.0), (f'SASRec τ*', tau_star)):
            rows[f'KL {name}'] = kl_rows(Pt, torch.log_softmax(res['lg'] / t, 1)).numpy()
        rows['R@50 SASRec'] = recall50(res['lg'].topk(50, 1).indices, tg).numpy()
    for key, label in names.items():
        if key not in res:
            continue
        for K in args.K:
            C = subsample(res[key], K)
            rows[f'KL {label} K={K}'] = kl_rows(Pt, freq_logq(C, K, alpha_star[(key, K)])).numpy()
        C = res[key]
        rows[f'без сэмплов {label}'] = (Pt * (C == 0)).sum(1).numpy()
        rows[f'R@50 {label}'] = recall50((C + tie(C.shape)).topk(50, 1).indices, tg).numpy()

    out = args.out or D / f'kl_test{len(test)}.csv'
    rows.to_csv(out, index=False)

    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 40)
    cols = [c for c in rows.columns if c.startswith(('H(', 'пол', 'F_', 'KL', 'без'))]
    tab = rows.groupby('family', sort=False)[cols].mean()
    tab.loc['все'] = rows[cols].mean()
    print('\n=== KL(истина ‖ модель), наты, средние по пользователям test')
    print(tab.round(3).to_string())
    rc = [c for c in rows.columns if c.startswith('R@50')]
    rt = rows.groupby('family', sort=False)[rc].mean()
    rt.loc['все'] = rows[rc].mean()
    print('\n=== Recall@50 по ответам test')
    print(rt.round(3).to_string())

    if sasrec is not None:
        a = 'KL SASRec τ*'
        rng = np.random.default_rng(0)
        for label in ('COSMOS', 'идеальная диффузия'):
            b = f'KL {label} K={max(args.K)}'
            if b not in rows:
                continue
            print(f'\n=== {a} − {b} (> 0 — диффузия ближе к истине): среднее и 95 % бутстреп по пользователям')
            for fam, x in [*rows.groupby('family', sort=False), ('все', rows)]:
                dlt = (x[a] - x[b]).to_numpy()
                bs = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(args.boot)]
                print(f'  {fam:8s} {dlt.mean():+.3f} [{np.quantile(bs, 0.025):+.3f}; {np.quantile(bs, 0.975):+.3f}]')
    print(f'→ {out}')


if __name__ == '__main__':
    main()
