"""
Безусловная диффузия по каталогу товаров: может ли денойзер выучить само облако товаров, без истории.

Данные — эмбеддинги Qwen товаров, каждый товар с равным весом, предобработка как у
configs/toys_temporal/cosmos_text_z_*.yaml (центрирование, один глобальный std, без PCA; статистики —
по всему каталогу, как у условных моделей). Случайные VAL_FRAC товаров отложены: на них считается
валидационный лосс, а в eval — доля сэмплов, попавших к ним (обобщение против запоминания).

Денойзер (--arch):
    cosmos — CosmosDenoiser с теми же гиперпараметрами; вместо токенов истории — один обучаемый
             постоянный токен (внимание к одному ключу даёт постоянный вектор, так что модель безусловная);
    mlp    — простая MLP над конкатенацией [x_t, t/T]: Linear(d+1, H) → SiLU → Linear(H, H) → SiLU →
             Linear(H, d), без остаточных связей и нормировок; t/T ∈ [0, 1] — доля шума.
Процесс — DDPM, T = 1000, линейное расписание, MSE на x̂_0, как у cosmos_text_z_mse.

Валидация каждые VAL_EVERY шагов: MSE x̂_0 на val-товарах и на стольких же train-товарах при
фиксированных t (равномерная сетка по 0…T−1) и шуме, целиком и по окнам t (BANDS).

Эталон — идеальный денойзер по train-товарам (апостериорное среднее, «идеальный запоминатель»):
    x̂_0*(x_t) = Σ_i w_i e_i,   w = softmax(−‖x_t − √ᾱ_t e_i‖² / (2 (1 − ᾱ_t))).
На train-товарах у него минимальный возможный MSE; его сэмплы — копии train-товаров.

    python scripts/uncond_diffusion.py train --arch mlp       # → checkpoints/uncond/mlp_z_mse
    python scripts/uncond_diffusion.py train --arch cosmos    # → checkpoints/uncond/cosmos_z_mse
    python scripts/uncond_diffusion.py eval  --arch mlp       # все step_*.pt и эталоны
    python scripts/uncond_diffusion.py eval  --arch mlp --samples 5000 --no-ideal-1000
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import load_item_embeddings
from models.cosmos import CosmosDenoiser, HistoryContext
from models.processes import DDPM
from whitening import preprocess_items

EMB_PATH = ROOT / 'data/processed/toys/qwen3-embedding-0.6b_text.pickle'
OUT_ROOT = ROOT / 'checkpoints/uncond'
ARCHS    = ('cosmos', 'mlp')

PREPROCESS = dict(center=True, pca=None, scale_std='global')      # = cosmos_text_z_*
MODEL = dict(n_blocks=2, denoiser_heads=4, mlp_mult=4, denoiser_dropout=0.0, T=1000, beta_schedule='linear')
MLP_HIDDEN = 4096
TRAIN = dict(steps=50_000, batch_size=1024, lr=1e-4, weight_decay=0.0, grad_clip=1.0,
             log_every=500, save_every=10_000, seed=42)
VAL_FRAC, SPLIT_SEED = 0.1, 0
VAL_EVERY = 1000
BANDS = ((0, 500), (500, 750), (750, 1000))     # окна t для валидационного лосса
EVAL_SEED = 42
T_GRID = [0, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 999]


# --------------------------------------------------------------------------- #
# Данные
# --------------------------------------------------------------------------- #

def load_items(device):
    """Сырые нормированные эмбеддинги (N, D) float64, предобработанные (N, D) на device, μ и делитель."""
    raw = load_item_embeddings(EMB_PATH).astype(np.float64)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    z = preprocess_items(raw.astype(np.float32), cache_base=None, **PREPROCESS)
    mu = raw.mean(0)
    scale = float(np.sqrt((raw - mu).var(axis=0).mean()))     # тот же делитель, что в preprocess_items
    return raw, torch.from_numpy(z).float().to(device), mu, scale


def item_split(n: int, out: Path) -> tuple[np.ndarray, np.ndarray]:
    """Индексы train и val; сохраняются в out/split.npz, при повторном запуске читаются оттуда."""
    path = out / 'split.npz'
    if path.exists():
        s = np.load(path)
        return s['train'], s['val']
    perm = np.random.default_rng(SPLIT_SEED).permutation(n)
    n_val = int(round(VAL_FRAC * n))
    val, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    np.savez(path, train=tr, val=val)
    return tr, val


def fixed_batch(x0: torch.Tensor, seed: int):
    """Фиксированные t (равномерная сетка по 0…T−1) и шум для валидации: каждая точка лога сравнима."""
    g = torch.Generator(device=x0.device).manual_seed(seed)
    n = x0.shape[0]
    t = torch.linspace(0, MODEL['T'] - 1, n, device=x0.device).round().long()
    t = t[torch.randperm(n, device=x0.device, generator=g)]
    eps = torch.randn(x0.shape, device=x0.device, generator=g)
    return t, eps


# --------------------------------------------------------------------------- #
# Модели
# --------------------------------------------------------------------------- #

def make_ctx(n: int, token: torch.Tensor) -> HistoryContext:
    """Условие из одного постоянного токена для n строк цели."""
    dev = token.device
    return HistoryContext(seq=token.expand(n, 1, -1), rows=torch.ones(n, 1, dtype=torch.bool, device=dev),
                          attn_mask=torch.zeros(n, 1, 1, 1, device=dev),
                          distance=torch.zeros(1, 1, dtype=torch.long, device=dev))


class MLPDenoiser(nn.Module):
    """x̂_0 = MLP([x_t, t/T]); условие ctx не читает. Интерфейс денойзера для DDPM."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.d = d
        self.mlp = nn.Sequential(nn.Linear(d + 1, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, d))

    def forward(self, x, ctx, tau):
        return self.mlp(torch.cat([x, (1.0 - tau)[:, None].to(x.dtype)], dim=-1))   # 1 − τ = t / T

    def guided(self, x, ctx, tau, w):
        return self(x, ctx, tau)

    def noise_like(self, ctx):
        return torch.randn(int(ctx.rows.sum()), self.d, device=ctx.seq.device)


class Uncond(nn.Module):
    """Денойзер (cosmos или mlp) + постоянный токен вместо истории (mlp его не читает)."""

    def __init__(self, d: int, arch: str):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f'arch должен быть одним из {ARCHS}, получено {arch!r}')
        self.net = (CosmosDenoiser(d, MODEL['denoiser_heads'], MODEL['n_blocks'], max_seq_len=1,
                                   mlp_mult=MODEL['mlp_mult'], dropout=MODEL['denoiser_dropout'])
                    if arch == 'cosmos' else MLPDenoiser(d, MLP_HIDDEN))
        self.token = nn.Parameter(torch.randn(d) * 0.02, requires_grad=arch == 'cosmos')
        self.process = DDPM(MODEL['T'], MODEL['beta_schedule'])

    def ctx(self, n: int) -> HistoryContext:
        return make_ctx(n, self.token)

    def denoise(self, x_t, tau):
        return self.net(x_t, self.ctx(x_t.shape[0]), tau)

    def loss(self, x0: torch.Tensor) -> torch.Tensor:
        return self.process.loss(self.net, x0, self.ctx(x0.shape[0]))

    @torch.no_grad()
    def sample(self, n: int, num_steps: int) -> torch.Tensor:
        return self.process.sample(self.net, self.ctx(n), num_steps, 0.0)


class IdealDenoiser:
    """Апостериорное среднее по набору товаров; интерфейс денойзера для DDPM.sample."""

    def __init__(self, items: torch.Tensor, process: DDPM, chunk: int = 1024):
        self.E, self.sq, self.process, self.chunk = items, (items ** 2).sum(1), process, chunk

    def __call__(self, x, ctx, tau):
        t = ((1.0 - tau) * self.process.T).round().long().clamp(0, self.process.T - 1)
        out = []
        for i in range(0, x.shape[0], self.chunk):
            ab = self.process.alphas_cumprod[t[i:i + self.chunk]][:, None]
            logits = (ab.sqrt() * (x[i:i + self.chunk] @ self.E.T) - 0.5 * ab * self.sq) / (1.0 - ab)
            out.append(torch.softmax(logits, dim=-1) @ self.E)
        return torch.cat(out)

    def denoise(self, x_t, tau):
        return self(x_t, None, tau)

    def guided(self, x, ctx, tau, w):
        return self(x, ctx, tau)

    def noise_like(self, ctx):
        return torch.randn(int(ctx.rows.sum()), self.E.shape[1], device=self.E.device)


@torch.no_grad()
def band_mse(denoise, process, x0, t, eps, chunk=4096) -> dict[str, float]:
    """MSE x̂_0 целиком и по окнам BANDS при заданных t и шуме."""
    err = []
    for i in range(0, x0.shape[0], chunk):
        a, tt, e = x0[i:i + chunk], t[i:i + chunk], eps[i:i + chunk]
        ab = process.alphas_cumprod[tt][:, None]
        x_hat = denoise(ab.sqrt() * a + (1 - ab).sqrt() * e, process.tau(tt))
        err.append(((x_hat.float() - a) ** 2).mean(1))
    err = torch.cat(err)
    out = {'все t': err.mean().item()}
    for lo, hi in BANDS:
        m = (t >= lo) & (t < hi)
        out[f't {lo}–{hi - 1}'] = err[m].mean().item()
    return out


# --------------------------------------------------------------------------- #
# Обучение
# --------------------------------------------------------------------------- #

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg = {**TRAIN, 'steps': args.steps or TRAIN['steps']}
    torch.manual_seed(cfg['seed'])
    _, items, _, _ = load_items(device)
    N, D = items.shape
    tr_idx, val_idx = item_split(N, out)
    tr_items = items[torch.from_numpy(tr_idx).to(device)]
    val_items = items[torch.from_numpy(val_idx).to(device)]

    # валидация: все val-товары и столько же фиксированных train-товаров, t и шум фиксированы
    g = np.random.default_rng(SPLIT_SEED + 1)
    tr_probe = tr_items[torch.from_numpy(g.choice(len(tr_idx), len(val_idx), replace=False)).to(device)]
    probes = {'val': (val_items, *fixed_batch(val_items, 1)), 'train': (tr_probe, *fixed_batch(tr_probe, 2))}

    cfg_path = out / 'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text(encoding='utf-8'))['arch'] != args.arch:
        raise ValueError(f'{out}: там прогон другой архитектуры; смените --out')
    model = Uncond(D, args.arch).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    step = 0
    latest = out / 'latest.pt'
    if latest.exists():
        ck = torch.load(latest, map_location=device)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); step = ck['step']
        print(f'Продолжение с шага {step}')

    info = {'arch': args.arch, 'preprocess': PREPROCESS,
            'model': MODEL if args.arch == 'cosmos' else {'hidden': MLP_HIDDEN, 'T': MODEL['T'],
                                                          'beta_schedule': MODEL['beta_schedule']},
            'train': cfg, 'n_items': N, 'n_train_items': len(tr_idx), 'n_val_items': len(val_idx), 'd': D,
            'val_every': VAL_EVERY, 'bands': BANDS, 'params': sum(p.numel() for p in params)}
    cfg_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{args.arch}: {len(tr_idx):,} train + {len(val_idx):,} val товаров × {D}, обучаемых параметров '
          f'{info["params"]:,}, шагов {cfg["steps"]:,} по {cfg["batch_size"]} '
          f'(≈{cfg["steps"] * cfg["batch_size"] / len(tr_idx):.0f} проходов по train-товарам)')

    # опора: идеальный запоминатель train-товаров на тех же валидационных t и шуме
    ideal = IdealDenoiser(tr_items, model.process)
    ref = {name: band_mse(ideal.denoise, model.process, *p) for name, p in probes.items()}
    print('Идеальный денойзер по train-товарам (нижняя граница на train, «запоминатель» на val):')
    for name, r in ref.items():
        print(f'   {name:>5}: ' + ', '.join(f'{k} {v:.4f}' for k, v in r.items()))
    (out / 'ideal_val_mse.json').write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding='utf-8')

    tr_log = open(out / 'log_train.csv', 'a', newline='', encoding='utf-8')
    val_log = open(out / 'log_val.csv', 'a', newline='', encoding='utf-8')
    tw, vw = csv.writer(tr_log), csv.writer(val_log)
    val_cols = [f'{name} {k}' for name in probes for k in ref['val']]
    if step == 0:
        tw.writerow(['step', 'loss', 'elapsed_s'])
        vw.writerow(['step'] + val_cols)

    gen = torch.Generator(device=device).manual_seed(cfg['seed'] + step)
    use_amp = device.type == 'cuda'
    t0, run = time.time(), 0.0
    model.train()
    while step < cfg['steps']:
        idx = torch.randint(len(tr_idx), (cfg['batch_size'],), device=device, generator=gen)   # равномерно
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss = model.loss(tr_items[idx])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, cfg['grad_clip'])
        opt.step()
        step += 1
        run += loss.item()
        if step % cfg['log_every'] == 0:
            el = time.time() - t0
            tw.writerow([step, round(run / cfg['log_every'], 6), round(el)]); tr_log.flush()
            print(f'шаг {step:>6}/{cfg["steps"]} | loss {run / cfg["log_every"]:.4f} | {el:.0f} с', flush=True)
            run = 0.0
        if step % VAL_EVERY == 0:
            model.eval()
            res = {name: band_mse(model.denoise, model.process, *p) for name, p in probes.items()}
            model.train()
            vw.writerow([step] + [round(res[name][k], 6) for name in probes for k in res[name]]); val_log.flush()
            print('   val: ' + ', '.join(f'{k} {v:.4f}' for k, v in res['val'].items())
                  + f'   (train: все t {res["train"]["все t"]:.4f})', flush=True)
        if step % cfg['save_every'] == 0 or step == cfg['steps']:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step}, latest)
            torch.save({'model': model.state_dict(), 'step': step}, out / f'step_{step:06d}.pt')
    tr_log.close(); val_log.close()
    print('Готово')


# --------------------------------------------------------------------------- #
# Оценка
# --------------------------------------------------------------------------- #

class Ref:
    """Всё, что нужно метрикам сэмплов: каталог в обоих пространствах, кластеры, ближайшие соседи."""

    def __init__(self, raw, items, mu, scale, val_idx, device, k_clusters=100):
        self.items, self.scale = items, scale
        self.raw_n = F.normalize(torch.from_numpy(raw).float().to(device), dim=-1)
        self.m = F.normalize(torch.from_numpy(mu).float().to(device), dim=0)
        self.mu = torch.from_numpy(mu).float().to(device)
        self.is_val = np.zeros(items.shape[0], dtype=bool)
        self.is_val[val_idx] = True
        from sklearn.cluster import KMeans
        km = KMeans(k_clusters, n_init=1, random_state=0).fit(items.cpu().numpy())
        self.cent = torch.from_numpy(km.cluster_centers_).float().to(device)
        self.p_items = np.bincount(km.labels_, minlength=k_clusters) / len(km.labels_)

    def nn(self, q_raw, exclude_self=None):
        q = F.normalize(q_raw, dim=-1)
        best, arg = [], []
        for i in range(0, q.shape[0], 2048):
            s = q[i:i + 2048] @ self.raw_n.T
            if exclude_self is not None:
                s[torch.arange(s.shape[0]), exclude_self[i:i + 2048]] = -2
            v, j = s.max(1)
            best.append(v); arg.append(j)
        return torch.cat(best).cpu().numpy(), torch.cat(arg).cpu().numpy()

    def metrics(self, z, exclude_self=None):
        S = z.shape[0]
        raw = z * self.scale + self.mu
        ang = torch.rad2deg(torch.arccos(F.cosine_similarity(raw, self.m[None]).clamp(-1, 1))).cpu().numpy()
        cos_nn, arg = self.nn(raw, exclude_self)
        lab = torch.cdist(z, self.cent).argmin(1).cpu().numpy()
        p = np.bincount(lab, minlength=len(self.p_items)) / S
        N = self.items.shape[0]
        return {'‖z‖ медиана': z.norm(dim=1).median().item(),
                'угол с m 5 %': np.percentile(ang, 5), 'угол с m 50 %': np.median(ang),
                'угол с m 95 %': np.percentile(ang, 95),
                'cos ближ. 5 %': np.percentile(cos_nn, 5), 'cos ближ. 50 %': np.median(cos_nn),
                'доля копий (cos > 0,999)': np.mean(cos_nn > 0.999),
                f'ближ. из val (≈{VAL_FRAC:.0%} при обобщении)': self.is_val[arg].mean(),
                'уникальных ближ. / ожидаемо': len(np.unique(arg)) / (N * (1 - (1 - 1 / N) ** S)),
                'TV по 100 кластерам': 0.5 * np.abs(p - self.p_items).sum()}


@torch.no_grad()
def per_t_mse(denoise, x0, process):
    """MSE x̂_0 на каждом t из T_GRID на одних и тех же товарах и шуме."""
    g = torch.Generator(device=x0.device).manual_seed(EVAL_SEED)
    eps = torch.randn(x0.shape, device=x0.device, generator=g)
    out = {}
    for t in T_GRID:
        tt = torch.full((x0.shape[0],), t, device=x0.device)
        ab = process.alphas_cumprod[tt][:, None]
        out[t] = F.mse_loss(denoise(ab.sqrt() * x0 + (1 - ab).sqrt() * eps, process.tau(tt)), x0).item()
    return out


def evaluate(args):
    device = torch.device('cuda')
    out = Path(args.out)
    cfg = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    raw, items, mu, scale = load_items(device)
    N, D = items.shape
    tr_idx, val_idx = item_split(N, out)
    tr_items = items[torch.from_numpy(tr_idx).to(device)]
    val_items = items[torch.from_numpy(val_idx).to(device)]
    tr_probe = tr_items[torch.from_numpy(
        np.random.default_rng(SPLIT_SEED + 1).choice(len(tr_idx), len(val_idx), replace=False)).to(device)]
    ref = Ref(raw, items, mu, scale, val_idx, device)
    process = DDPM(MODEL['T'], MODEL['beta_schedule']).to(device)
    ideal = IdealDenoiser(tr_items, process)
    S = args.samples
    rows, mse = {}, {}

    def seeded(fn):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(EVAL_SEED)
            return fn()

    # опоры: выборка самих товаров, гауссов нуль, идеальный денойзер по train-товарам
    pick = torch.from_numpy(np.random.default_rng(EVAL_SEED).choice(N, S, replace=False)).to(device)
    rows['товары (выборка)'] = ref.metrics(items[pick], exclude_self=pick)
    lam, V = np.linalg.eigh(np.cov(raw, rowvar=False))
    nul = mu + (np.random.default_rng(EVAL_SEED).standard_normal((S, D)) * np.sqrt(lam.clip(min=0))) @ V.T
    nul /= np.linalg.norm(nul, axis=1, keepdims=True)
    rows['гауссов нуль'] = ref.metrics((torch.from_numpy(nul).float().to(device) - ref.mu) / scale)
    zero_ctx = make_ctx(S, torch.zeros(D, device=device))
    for steps in ([50] if args.no_ideal_1000 else [50, 1000]):
        rows[f'идеальный, {steps} шагов'] = ref.metrics(seeded(lambda: process.sample(ideal, zero_ctx, steps, 0.0)))
    for name, x0 in (('val', val_items), ('train', tr_probe)):
        mse[(name, 'идеальный (по train)')] = per_t_mse(ideal.denoise, x0, process)
        mse[(name, 'x̂_0 = 0 (среднее)')] = per_t_mse(lambda x, tau: torch.zeros_like(x), x0, process)

    ckpts = sorted(out.glob('step_*.pt'))
    for ck in ckpts:
        model = Uncond(D, cfg['arch']).to(device)
        model.load_state_dict(torch.load(ck, map_location=device)['model'])
        model.eval()
        name = f'модель, шаг {int(ck.stem.split("_")[1]):,}'
        for part, x0 in (('val', val_items), ('train', tr_probe)):
            mse[(part, name)] = per_t_mse(model.denoise, x0, process)
        for steps in ([50, 1000] if ck == ckpts[-1] else [50]):
            rows[f'{name}, {steps} шагов'] = ref.metrics(seeded(lambda: model.sample(S, steps)))
        print(f'{ck.name}: готово', flush=True)

    pd.set_option('display.width', 250)
    table = pd.DataFrame(rows).T
    mse_t = pd.DataFrame(mse).T
    mse_t.columns = [f't={t}' for t in T_GRID]
    print(f'\n{cfg["arch"]}: сэмплы, {S:,} на генератор\n' + table.round(3).to_string())
    print('\nMSE x̂_0 по шагу t (на координату; x̂_0 = 0 — предсказывать среднее)\n' + mse_t.round(4).to_string())
    table.to_csv(out / 'eval_samples.csv')
    mse_t.to_csv(out / 'eval_mse_by_t.csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('train', 'eval'):
        p = sub.add_parser(name)
        p.add_argument('--arch', choices=ARCHS, default='cosmos')
        p.add_argument('--out', default=None, help='по умолчанию checkpoints/uncond/<arch>_z_mse')
        if name == 'train':
            p.add_argument('--steps', type=int, default=None)
        else:
            p.add_argument('--samples', type=int, default=10_000)
            p.add_argument('--no-ideal-1000', action='store_true')
    args = ap.parse_args()
    args.out = args.out or str(OUT_ROOT / f'{args.arch}_z_mse')
    (train if args.cmd == 'train' else evaluate)(args)


if __name__ == '__main__':
    main()
