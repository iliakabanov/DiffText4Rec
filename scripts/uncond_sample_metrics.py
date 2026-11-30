"""
Насколько сэмплы безусловной диффузии повторяют распределение товаров. Все расстояния — евклидовы в z
(пространство модели); у самих товаров они монотонны с косинусом исходных векторов.

Опоры: R — 10 000 случайных товаров (эталон для метрик 1–4); «товары» — другие 10 000 товаров, не
пересекающиеся с R (уровень шума); гауссов нуль N(0, Σ_z); идеальный денойзер по train-товарам.

1. Реалистичность и полнота (k-NN шары, k = K):
   precision / recall — Kynkäänniemi et al. 2019; density / coverage — Naeem et al. 2020.
2. Различитель (C2ST): точность классификатора «генератор против R» на отложенных 30 %
   (линейный и MLP); 0,5 — неотличимы.
3. Пропорции по уровням дерева Ward каталога: TV между долями товаров и сэмплов (сэмпл — в кластер
   своего ближайшего товара) при k ∈ WARD_K.
4. Локальная структура самих сэмплов: расстояние до ближайшего другого сэмпла (‖·‖²/d) и силуэт
   (евклидов) Ward-кластеризации сэмплов при разных k.
5. Спектр: дисперсия по полосам главных компонент товаров.
6. Запоминание: копии (cos > 0,999), доля ближайших из val, authenticity (Alaa et al. 2022) —
   доля сэмплов, которые к ближайшему train-товару не ближе, чем он к своему train-соседу;
   опора — сами val-товары.

    python scripts/uncond_sample_metrics.py --arch mlp
    python scripts/uncond_sample_metrics.py --arch mlp --ckpt step_030000.pt --samples 5000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uncond_diffusion as ud                       # noqa: E402

WARD_PATH = ud.OUT_ROOT / 'ward_items.npy'
WARD_K = (10, 100, 1000, 10000)
SIL_K = (10, 100, 500, 1000, 2000, 3000, 5000)
K = 5
SEED = 42


# --------------------------------------------------------------------------- #
# 1. k-NN шары
# --------------------------------------------------------------------------- #

def pairwise_min_count(A, B, radii_B, chunk=2048):
    """Для каждой точки A: сколько шаров B(b_j, r_j) её содержат, и есть ли хоть один."""
    cnt = []
    for i in range(0, A.shape[0], chunk):
        d = torch.cdist(A[i:i + chunk], B)
        cnt.append((d <= radii_B[None]).sum(1))
    return torch.cat(cnt)


def kth_nn_radius(X, k, chunk=2048):
    """Расстояние каждой точки X до её k-го соседа внутри X (без себя)."""
    out = []
    for i in range(0, X.shape[0], chunk):
        d = torch.cdist(X[i:i + chunk], X)
        out.append(d.topk(k + 1, largest=False).values[:, k])
    return torch.cat(out)


def prdc(R, Fk, r_R):
    r_F = kth_nn_radius(Fk, K)
    in_R = pairwise_min_count(Fk, R, r_R)                 # (|F|,) сколько шаров товаров содержат сэмпл
    in_F = pairwise_min_count(R, Fk, r_F)                 # (|R|,) сколько шаров сэмплов содержат товар
    cov = []                                              # товар покрыт, если в его шаре есть хоть один сэмпл
    for i in range(0, R.shape[0], 2048):
        d = torch.cdist(R[i:i + 2048], Fk)
        cov.append((d.min(1).values <= r_R[i:i + 2048]))
    cov = torch.cat(cov)
    return {'precision': (in_R > 0).float().mean().item(), 'recall': (in_F > 0).float().mean().item(),
            'density': (in_R.float().sum() / (K * Fk.shape[0])).item(), 'coverage': cov.float().mean().item()}


# --------------------------------------------------------------------------- #
# 2. C2ST
# --------------------------------------------------------------------------- #

def c2st(R, Fk, hidden):
    g = torch.Generator(device=R.device).manual_seed(SEED)
    X = torch.cat([R, Fk]); y = torch.cat([torch.zeros(len(R)), torch.ones(len(Fk))]).to(R.device)
    perm = torch.randperm(len(X), device=X.device, generator=g)
    n_tr = int(0.7 * len(X))
    tr, te = perm[:n_tr], perm[n_tr:]
    torch.manual_seed(SEED)
    D = X.shape[1]
    net = (nn.Linear(D, 1) if hidden == 0 else
           nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)))
    net = net.to(X.device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scale = X[tr].std()
    for _ in range(30):
        for b in torch.randperm(n_tr, device=X.device, generator=g).split(256):
            idx = tr[b]
            loss = F.binary_cross_entropy_with_logits(net(X[idx] / scale).squeeze(1), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = ((net(X[te] / scale).squeeze(1) > 0).float() == y[te]).float().mean().item()
    return acc


# --------------------------------------------------------------------------- #
# 3–4. Ward
# --------------------------------------------------------------------------- #

def nearest(A, B, chunk=2048):
    v, j = [], []
    for i in range(0, A.shape[0], chunk):
        d = torch.cdist(A[i:i + chunk], B)
        m = d.min(1)
        v.append(m.values); j.append(m.indices)
    return torch.cat(v), torch.cat(j)


def ward_tv(nn_item, ward_labels):
    out = {}
    for k, lab in ward_labels.items():
        p = np.bincount(lab, minlength=k) / len(lab)
        q = np.bincount(lab[nn_item], minlength=k) / len(nn_item)
        out[f'TV Ward k={k}'] = 0.5 * np.abs(p - q).sum()
    return out


def self_structure(Fk):
    import fastcluster
    from scipy.cluster.hierarchy import fcluster
    from sklearn.metrics import silhouette_score
    d = []
    for i in range(0, Fk.shape[0], 2048):
        dd = torch.cdist(Fk[i:i + 2048], Fk).pow(2)
        dd[torch.arange(dd.shape[0]), torch.arange(i, i + dd.shape[0])] = float('inf')
        d.append(dd.min(1).values / Fk.shape[1])
    d = torch.cat(d).cpu().numpy()
    X = Fk.cpu().numpy().astype(np.float64)
    L = fastcluster.linkage_vector(X, method='ward', metric='euclidean')
    out = {'до ближ. сэмпла ‖·‖²/d, медиана': float(np.median(d)), 'дубликатов среди сэмплов': float(np.mean(d < 1e-8))}
    for k in SIL_K:
        lab = fcluster(L, k, criterion='maxclust')
        out[f'силуэт k={k}'] = silhouette_score(X, lab, metric='euclidean', sample_size=None)
    return out


# --------------------------------------------------------------------------- #
# 5–6. Спектр, запоминание
# --------------------------------------------------------------------------- #

def spectrum(Fk, V, mean):
    var = ((Fk - mean) @ V).var(0)
    return {'дисперсия всего': var.sum().item(), 'в ГК 1–10': var[:10].sum().item(),
            'в ГК 11–178': var[10:178].sum().item(), 'в ГК 179–1024': var[178:].sum().item()}


def memorization(Fk, items, raw_n, tr_items, tr_nn_dist, is_val, scale, mu):
    q = F.normalize(Fk * scale + mu, dim=-1)
    cos, j = [], []
    for i in range(0, q.shape[0], 2048):
        s = q[i:i + 2048] @ raw_n.T
        m = s.max(1)
        cos.append(m.values); j.append(m.indices)
    cos, j = torch.cat(cos), torch.cat(j).cpu().numpy()
    d_f, j_tr = nearest(Fk, tr_items)
    auth = (d_f >= tr_nn_dist[j_tr]).float().mean().item()
    return {'копий (cos > 0,999)': (cos > 0.999).float().mean().item(), 'ближ. из val': float(is_val[j].mean()),
            'authenticity': auth}


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arch', choices=ud.ARCHS, default='mlp')
    ap.add_argument('--out', default=None)
    ap.add_argument('--ckpt', default=None, help='имя чекпойнта; по умолчанию последний step_*.pt')
    ap.add_argument('--samples', type=int, default=10_000)
    args = ap.parse_args()
    out = Path(args.out or ud.OUT_ROOT / f'{args.arch}_z_mse')
    dev = torch.device('cuda')
    S = args.samples
    t0 = time.time()

    cfg = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    raw, items, mu_np, scale = ud.load_items(dev)
    N, D = items.shape
    tr_idx, val_idx = ud.item_split(N, out)
    mu = torch.from_numpy(mu_np).float().to(dev)
    raw_n = F.normalize(torch.from_numpy(raw).float().to(dev), dim=-1)
    is_val = np.zeros(N, dtype=bool); is_val[val_idx] = True
    tr_items = items[torch.from_numpy(tr_idx).to(dev)]
    val_items = items[torch.from_numpy(val_idx).to(dev)]
    tr_nn = kth_nn_radius(tr_items, 1)                      # train-товар → ближайший другой train-товар

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(N)
    R = items[torch.from_numpy(perm[:S]).to(dev)]
    r_R = kth_nn_radius(R, K)
    cov = np.cov(items.cpu().numpy(), rowvar=False)
    lam, V = np.linalg.eigh(cov); lam, V = lam[::-1].copy(), V[:, ::-1].copy()
    Vt = torch.from_numpy(V).float().to(dev)
    mean = items.mean(0)

    from scipy.cluster.hierarchy import fcluster
    if not WARD_PATH.exists():
        import fastcluster
        print('дерево Ward по каталогу считается заново (~15 мин)', flush=True)
        np.save(WARD_PATH, fastcluster.linkage_vector(raw, method='ward', metric='euclidean'))
    Lw = np.load(WARD_PATH)
    ward_labels = {k: fcluster(Lw, k, criterion='maxclust') - 1 for k in WARD_K}

    process = ud.DDPM(ud.MODEL['T'], ud.MODEL['beta_schedule']).to(dev)
    ideal = ud.IdealDenoiser(tr_items, process)
    ck = out / (args.ckpt or sorted(out.glob('step_*.pt'))[-1].name)
    model = ud.Uncond(D, cfg['arch']).to(dev)
    model.load_state_dict(torch.load(ck, map_location=dev)['model']); model.eval()

    def seeded(fn):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(SEED)
            return fn()

    gens = {
        'товары (не из R)': items[torch.from_numpy(perm[S:2 * S]).to(dev)],
        'гауссов нуль': torch.from_numpy((rng.standard_normal((S, D)) * np.sqrt(lam.clip(min=0))) @ V.T).float().to(dev)
                        + mean,
        'идеальный, 50 шагов': seeded(lambda: process.sample(ideal, ud.make_ctx(S, torch.zeros(D, device=dev)), 50, 0.0)),
        f'{cfg["arch"]}, 50 шагов': seeded(lambda: model.sample(S, 50)),
        f'{cfg["arch"]}, 1000 шагов': seeded(lambda: model.sample(S, 1000)),
    }
    print(f'{ck.name}: сэмплы готовы за {time.time() - t0:.0f} с', flush=True)

    rows = {}
    for name, Fk in gens.items():
        r = {}
        r.update(prdc(R, Fk, r_R))
        r['C2ST линейный'] = c2st(R, Fk, hidden=0)
        r['C2ST MLP'] = c2st(R, Fk, hidden=256)
        _, nn_item = nearest(Fk, items)
        r.update(ward_tv(nn_item.cpu().numpy(), ward_labels))
        r.update(self_structure(Fk))
        r.update(spectrum(Fk, Vt, mean))
        r.update(memorization(Fk, items, raw_n, tr_items, tr_nn, is_val, scale, mu))
        rows[name] = r
        print(f'{name}: готово ({time.time() - t0:.0f} с)', flush=True)
    rows['val-товары (опора для запоминания)'] = memorization(val_items, items, raw_n, tr_items, tr_nn, is_val,
                                                              scale, mu)

    df = pd.DataFrame(rows).T
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 50)
    blocks = {
        '1. реалистичность и полнота (k = 5)': ['precision', 'density', 'recall', 'coverage'],
        '2. различитель (точность, 0,5 — неотличимы)': ['C2ST линейный', 'C2ST MLP'],
        '3. пропорции по уровням дерева Ward каталога (TV)': [f'TV Ward k={k}' for k in WARD_K],
        '4. структура среди самих сэмплов': ['до ближ. сэмпла ‖·‖²/d, медиана', 'дубликатов среди сэмплов']
                                             + [f'силуэт k={k}' for k in SIL_K],
        '5. спектр': ['дисперсия всего', 'в ГК 1–10', 'в ГК 11–178', 'в ГК 179–1024'],
        '6. запоминание': ['копий (cos > 0,999)', 'ближ. из val', 'authenticity'],
    }
    for title, cols in blocks.items():
        print(f'\n{title}\n' + df[cols].dropna(how='all').round(3).to_string())
    df.to_csv(out / f'sample_metrics_{ck.stem}.csv')
    print(f'\nсохранено: {out / f"sample_metrics_{ck.stem}.csv"}  ({time.time() - t0:.0f} с)')


if __name__ == '__main__':
    main()
