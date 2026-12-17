"""
Синтетика «сфера»: где диффузия приближает распределение следующей книги лучше SASRec (docs: sasrec_diffusion_synthetic.md, 3.5).

Книги — N точек равномерно на единичной сфере S^{d−1} (как S_1024: нормы равны, скор = косинус, softmax = фон Мизес —
Фишер по каталогу). Сфера вложена в ℝ^D (D = --embed-dim) случайным ортонормированным базисом: ширина моделей D,
а семейство softmax(⟨v, e⟩) прежнее — скалярное произведение видит только проекцию v на d-мерное подпространство.
Радиус сферы √d: дисперсия координаты подпространства ≈ 1, как у шума DDPM; ближайшая книга не зависит от радиуса.

Группа g — истинная гладкая плотность ρ_g на сфере со случайной ориентацией; p(i | g) = ∫_{C_i} ρ_g (ячейка Вороного
книги i), оценивается Монте-Карло (--mc точек). Семейства (--families):
    vmf      одна мода фон Мизеса — Фишера (κ = --kappa): контроль, softmax почти точен (F_soft ≈ 0);
    cap      одна равномерная шапка углового радиуса --cap-deg (резкий край);
    two90    две шапки под 90°, веса 1:1;
    two180   две шапки напротив, 1:1;
    two180w  две шапки напротив, --heavy : 1 − --heavy;
    four     четыре шапки в вершинах правильного тетраэдра (первые 3 оси подпространства), поровну;
    ring     кольцо: полоса на угле --ring-deg от центра, ширина --ring-width-deg.
Пользователь — группа; история (history_len) и ответы (n_answers) — независимые сэмплы p(· | g) с повторами, поэтому
истинное распределение ответа при истории h — апостериорная смесь Σ_g P(g | h) p(· | g) (считается по true_p.npy и
users_meta; при 20 книгах истории P(g | h) почти всегда сосредоточена на своей группе). Повторы возможны —
в конфигах exclude_seen: false.

Полы (docs 3.2) для каждой группы, если не --no-floors: F_soft = inf_v KL(p ‖ softmax(⟨v, e⟩)) — выпуклая задача,
LBFGS; F_round(s) = KL(p ‖ округление ρ_g с гауссовым размытием s) — Монте-Карло; s в долях радиуса 1.

Формат как у scripts/make_synthetic.py: train_data.df (seq = история[:-1], next = история[-1]); val_data.df и
test_data.df (вся история, targets = ответы) — пользователи делятся пополам; data_statis.df; item_embeddings.pickle
(N, D) float32; items_meta.df; users_meta.df (user_id, group, split); groups_meta.df (семейство, веса, H(p), полы);
true_p.npy (G, N) float32; basis.npy (D, d) — вложение; params.json.

    python scripts/make_synthetic_sphere.py                      # d = 3, data/processed/synthetic_sphere_d3
    python scripts/make_synthetic_sphere.py --d 6                # свип по размерности: тот же N, шаг между книгами растёт
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from preprocess import SPLIT_COLUMNS   # noqa: E402

EVAL_COLUMNS = [*SPLIT_COLUMNS, 'targets']
FAMILIES = ('vmf', 'cap', 'two90', 'two180', 'two180w', 'four', 'ring')


@dataclass(frozen=True)
class SphereConfig:
    d:                int = 3
    embed_dim:        int = 64
    n_items:          int = 20_000
    families:         tuple[str, ...] = FAMILIES
    groups_per_family: int = 8
    users_per_group:  int = 400          # половина — val, половина — test
    history_len:      int = 20
    n_answers:        int = 5
    kappa:            float = 40.0       # vmf: средний угол ≈ √(2/κ) ≈ 13°
    cap_deg:          float = 20.0
    heavy:            float = 0.75       # two180w: вес тяжёлой моды
    ring_deg:         float = 60.0
    ring_width_deg:   float = 10.0
    mc:               int = 2_000_000    # точек Монте-Карло на группу для p и F_round
    floors_s:         tuple[float, ...] = (0.03, 0.08)
    seed:             int = 0


# --------------------------------------------------------------------------- #
# Сэмплинг на сфере S^{d−1}
# --------------------------------------------------------------------------- #

def angular(mu: torch.Tensor, log_dens, lo: float, hi: float, n: int, g: torch.Generator) -> torch.Tensor:
    """
    n точек x = cos θ · μ + sin θ · u: u — равномерно на единичной сфере, ортогональной μ; θ ∈ [lo, hi] с плотностью
    ∝ exp(log_dens(θ)) · sin^{d−2} θ (мера на S^{d−1}) — обратной функцией распределения по сетке.
    """
    d = mu.shape[0]
    grid = torch.linspace(lo, hi, 20_001, dtype=torch.float64, device=mu.device)
    logw = log_dens(grid) + (d - 2) * torch.log(torch.sin(grid).clamp(min=1e-300))
    w = torch.exp(logw - logw.max())
    cdf = torch.cumsum((w[1:] + w[:-1]) / 2, 0)
    cdf = torch.cat([cdf.new_zeros(1), cdf]) / cdf[-1]
    r = torch.rand(n, generator=g, dtype=torch.float64, device=mu.device)
    k = torch.searchsorted(cdf, r).clamp(1, len(grid) - 1)
    t = (r - cdf[k - 1]) / (cdf[k] - cdf[k - 1]).clamp(min=1e-300)
    theta = (grid[k - 1] + t * (grid[k] - grid[k - 1])).float()
    u = torch.randn(n, d, generator=g, device=mu.device)
    u = F.normalize(u - (u @ mu)[:, None] * mu, dim=1)
    return torch.cos(theta)[:, None] * mu + torch.sin(theta)[:, None] * u


def cap(mu, r, n, g):
    return angular(mu, lambda t: torch.zeros_like(t), 0.0, r, n, g)


def vmf(mu, kappa, n, g):
    return angular(mu, lambda t: kappa * torch.cos(t), 0.0, math.pi, n, g)


def band(mu, theta, width, n, g):
    return angular(mu, lambda t: torch.zeros_like(t), max(theta - width / 2, 0.0), min(theta + width / 2, math.pi), n, g)


def random_frame(d: int, g: torch.Generator, dev) -> torch.Tensor:
    """Случайная ортонормированная матрица d × d (строки — оси)."""
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g, device=dev, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).T.float()


def group_sampler(family: str, cfg: SphereConfig, R: torch.Tensor):
    """(sampler(n, g) → (n, d) точки ρ_g, веса мод, центры мод) для семейства в случайной ориентации R."""
    r, d = math.radians(cfg.cap_deg), cfg.d
    if family == 'vmf':
        mus, ws = [R[0]], [1.0]
        parts = [lambda n, g, m=R[0]: vmf(m, cfg.kappa, n, g)]
    elif family == 'cap':
        mus, ws = [R[0]], [1.0]
        parts = [lambda n, g, m=R[0]: cap(m, r, n, g)]
    elif family in ('two90', 'two180', 'two180w'):
        second = R[1] if family == 'two90' else -R[0]
        mus = [R[0], second]
        ws = [cfg.heavy, 1 - cfg.heavy] if family == 'two180w' else [0.5, 0.5]
        parts = [lambda n, g, m=m: cap(m, r, n, g) for m in mus]
    elif family == 'four':
        if d < 3:
            raise ValueError('four требует d ≥ 3')
        tet = torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=torch.float32, device=R.device)
        mus = [F.normalize(v @ R[:3], dim=0) for v in tet]
        ws = [0.25] * 4
        parts = [lambda n, g, m=m: cap(m, r, n, g) for m in mus]
    elif family == 'ring':
        mus, ws = [R[0]], [1.0]
        parts = [lambda n, g, m=R[0]: band(m, math.radians(cfg.ring_deg), math.radians(cfg.ring_width_deg), n, g)]
    else:
        raise ValueError(f'неизвестное семейство {family!r}; есть {FAMILIES}')

    def sampler(n: int, g: torch.Generator) -> torch.Tensor:
        k = torch.multinomial(torch.tensor(ws, device=R.device), n, replacement=True, generator=g)
        out = torch.empty(n, d, device=R.device)
        for j, f in enumerate(parts):
            idx = (k == j).nonzero().squeeze(1)
            if len(idx):
                out[idx] = f(len(idx), g)
        return out
    return sampler, ws, torch.stack(mus)


# --------------------------------------------------------------------------- #
# Округление, истина, полы
# --------------------------------------------------------------------------- #

def round_counts(X: torch.Tensor, E: torch.Tensor, chunk: int = 20_000) -> torch.Tensor:
    """Счётчики ближайших книг (книги на единичной сфере: ближайшая по L2 = argmax dot для любой точки ℝ^d)."""
    c = torch.zeros(len(E), dtype=torch.float64, device=E.device)
    for s in range(0, len(X), chunk):
        c += torch.bincount((X[s:s + chunk] @ E.T).argmax(1), minlength=len(E)).double()
    return c


def mc_probs(sampler, E, n, g, chunk=500_000, s: float = 0.0) -> torch.Tensor:
    c = torch.zeros(len(E), dtype=torch.float64, device=E.device)
    for k in range(0, n, chunk):
        X = sampler(min(chunk, n - k), g)
        if s:
            X = X + s * torch.randn(X.shape, generator=g, device=X.device)
        c += round_counts(X, E)
    return c / n


def kl(p: torch.Tensor, q: torch.Tensor) -> tuple[float, float]:
    """KL(p ‖ q) по носителю p (нули q зажаты до 1e-12) и масса p, где q = 0."""
    sup = p > 0
    zero = float(p[sup & (q <= 0)].sum())
    return float((p[sup] * (p[sup].log() - q[sup].clamp(min=1e-12).log())).sum()), zero


def f_soft(p: torch.Tensor, E: torch.Tensor) -> tuple[float, float]:
    """inf_v KL(p ‖ softmax(E v)) — выпуклая задача, LBFGS; (KL, ‖v‖) для единичных книг."""
    Ed, sup = E.double(), p > 0
    v = torch.zeros(E.shape[1], dtype=torch.float64, device=E.device, requires_grad=True)
    opt = torch.optim.LBFGS([v], max_iter=1000, tolerance_grad=1e-10, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = -(p[sup] * torch.log_softmax(Ed @ v, 0)[sup]).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    q = torch.softmax(Ed @ v.detach(), 0)
    return kl(p, q)[0], float(v.detach().norm())


def entropy(p: torch.Tensor) -> float:
    sup = p > 0
    return float(-(p[sup] * p[sup].log()).sum())


# --------------------------------------------------------------------------- #
# Сборка
# --------------------------------------------------------------------------- #

def generate(cfg: SphereConfig, floors: bool, dev) -> dict:
    g = torch.Generator(device=dev).manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    E = F.normalize(torch.randn(cfg.n_items, cfg.d, generator=g, device=dev), dim=1)          # книги на S^{d−1}
    basis = torch.linalg.qr(torch.randn(cfg.embed_dim, cfg.d, generator=g, device=dev, dtype=torch.float64))[0].float()

    groups, P = [], []
    t0 = time.time()
    for family in cfg.families:
        for _ in range(cfg.groups_per_family):
            R = random_frame(cfg.d, g, dev)
            sampler, ws, mus = group_sampler(family, cfg, R)
            p = mc_probs(sampler, E, cfg.mc, g)
            row = {'group': len(groups), 'family': family, 'weights': ws, 'centers': mus.cpu().numpy(),
                   'H': entropy(p), 'support': int((p > 0).sum())}
            if floors:
                row['F_soft'], row['v_norm'] = f_soft(p, E)
                for s in cfg.floors_s:
                    row[f'F_round_s{s:g}'], row[f'zero_s{s:g}'] = kl(p, mc_probs(sampler, E, cfg.mc, g, s=s))
            groups.append(row)
            P.append(p.float())
        print(f'  {family}: готово ({time.time() - t0:.0f} с)', flush=True)
    P = torch.stack(P)                                                                      # (G, N)

    # пользователи: история и ответы — независимые сэмплы p(· | g) с повторами
    train_rows, eval_rows, meta_rows = [], {'val': [], 'test': []}, []
    L, A = cfg.history_len, cfg.n_answers
    uid = 0
    for gi in range(len(groups)):
        draws = torch.multinomial(P[gi], cfg.users_per_group * (L + A), replacement=True, generator=g)
        draws = draws.view(cfg.users_per_group, L + A).cpu().numpy()
        for k in range(cfg.users_per_group):
            hist, ans = draws[k, :L].tolist(), draws[k, L:].tolist()
            split = 'val' if k < cfg.users_per_group // 2 else 'test'
            user = f'u{uid:06d}'
            train_rows.append((user, hist[:-1], L - 1, hist[-1]))
            eval_rows[split].append((user, hist, L, ans[0], ans))
            meta_rows.append((user, gi, split))
            uid += 1
    perm = rng.permutation(len(train_rows))                                                 # группы вперемешку
    df = lambda rows, cols: pd.DataFrame(rows, columns=cols)
    emb = (E @ basis.T) * math.sqrt(cfg.d)                                                  # (N, D), радиус √d
    return {
        'train': df(train_rows, SPLIT_COLUMNS).iloc[perm].reset_index(drop=True),
        'val': df(eval_rows['val'], EVAL_COLUMNS), 'test': df(eval_rows['test'], EVAL_COLUMNS),
        'users': df(meta_rows, ['user_id', 'group', 'split']),
        'groups': pd.DataFrame(groups), 'true_p': P.cpu().numpy(),
        'emb': emb.cpu().numpy().astype(np.float32), 'basis': basis.cpu().numpy(),
    }


def save(out: dict, cfg: SphereConfig, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out['train'].to_pickle(out_dir / 'train_data.df')
    out['val'].to_pickle(out_dir / 'val_data.df')
    out['test'].to_pickle(out_dir / 'test_data.df')
    pd.DataFrame({'seq_size': [cfg.history_len], 'item_num': [cfg.n_items]}).to_pickle(out_dir / 'data_statis.df')
    with open(out_dir / 'item_embeddings.pickle', 'wb') as f:
        pickle.dump(out['emb'], f)
    pd.DataFrame({'item': np.arange(cfg.n_items), 'is_new': False}).to_pickle(out_dir / 'items_meta.df')
    out['users'].to_pickle(out_dir / 'users_meta.df')
    out['groups'].to_pickle(out_dir / 'groups_meta.df')
    np.save(out_dir / 'true_p.npy', out['true_p'])
    np.save(out_dir / 'basis.npy', out['basis'])
    (out_dir / 'params.json').write_text(json.dumps(dataclasses.asdict(cfg), indent=2), encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--d', type=int, default=SphereConfig.d, help='сфера S^{d−1} в ℝ^d')
    ap.add_argument('--embed-dim', type=int, default=SphereConfig.embed_dim)
    ap.add_argument('--n-items', type=int, default=SphereConfig.n_items)
    ap.add_argument('--families', nargs='+', default=list(FAMILIES), choices=FAMILIES)
    ap.add_argument('--groups-per-family', type=int, default=SphereConfig.groups_per_family)
    ap.add_argument('--users-per-group', type=int, default=SphereConfig.users_per_group)
    ap.add_argument('--kappa', type=float, default=SphereConfig.kappa)
    ap.add_argument('--cap-deg', type=float, default=SphereConfig.cap_deg)
    ap.add_argument('--heavy', type=float, default=SphereConfig.heavy)
    ap.add_argument('--ring-deg', type=float, default=SphereConfig.ring_deg)
    ap.add_argument('--ring-width-deg', type=float, default=SphereConfig.ring_width_deg)
    ap.add_argument('--mc', type=int, default=SphereConfig.mc)
    ap.add_argument('--no-floors', action='store_true', help='не считать F_soft и F_round')
    ap.add_argument('--seed', type=int, default=SphereConfig.seed)
    ap.add_argument('--out', type=Path, help='по умолчанию data/processed/synthetic_sphere_d<d>')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    cfg = SphereConfig(d=args.d, embed_dim=args.embed_dim, n_items=args.n_items, families=tuple(args.families),
                       groups_per_family=args.groups_per_family, users_per_group=args.users_per_group,
                       kappa=args.kappa, cap_deg=args.cap_deg, heavy=args.heavy, ring_deg=args.ring_deg,
                       ring_width_deg=args.ring_width_deg, mc=args.mc, seed=args.seed)
    if cfg.embed_dim < cfg.d:
        raise ValueError('embed_dim должен быть ≥ d')
    out_dir = args.out or ROOT / f'data/processed/synthetic_sphere_d{cfg.d}'
    with torch.no_grad():
        out = generate(cfg, not args.no_floors, dev)
    save(out, cfg, out_dir)

    E = torch.as_tensor(out['emb'] @ out['basis'] / math.sqrt(cfg.d))                       # обратно на S^{d−1}
    nn = []
    for s in range(0, len(E), 4096):
        sim = E[s:s + 4096] @ E.T
        sim[torch.arange(len(sim)), torch.arange(s, s + len(sim))] = -2                      # без самой книги
        nn.append(sim.max(1).values)
    step = float(torch.sqrt((2 - 2 * torch.cat(nn)).clamp(min=0)).median())                  # хорда до соседки
    print(f'{out_dir}: книг {cfg.n_items:,} на S^{cfg.d - 1} в ℝ^{cfg.embed_dim}, шаг до соседки (медиана) {step:.3f}; '
          f'групп {len(out["groups"])}, пользователей {len(out["users"]):,} (val {len(out["val"]):,}, '
          f'test {len(out["test"]):,})')
    gm = out['groups']
    cols = ['H', 'support'] + [c for c in gm.columns if c.startswith(('F_', 'zero_', 'v_norm'))]
    pd.set_option('display.width', 250)
    print('\nСредние по семействам (наты):')
    print(gm.groupby('family', sort=False)[cols].mean().round(3).to_string())


if __name__ == '__main__':
    main()
