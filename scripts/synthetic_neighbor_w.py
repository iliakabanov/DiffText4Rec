"""
Проверка на синтетике: можно ли оценить распределение следующего товара w(h) по соседям из val и сделать по нему те же
выводы, что по настоящему w генератора.

ŵ(h): k самых похожих по истории других пользователей val, ответы делятся на две половины соседей (через одного по
рангу): по ŵ₁ строятся выдачи, по ŵ₂ — оцениваются (как две половины Монте-Карло в scripts/synthetic_G.py).
ŵ_i = (число ответов i у половины) / (5 · размер половины) — та же шкала, что w_i = P(i ∈ F_u)/5; товары истории
пользователя обнулены (выдача без истории).
Сходство историй (косинус):
    mean    — средний эмбеддинг истории (контроль: усредняет моды);
    bagC    — гистограмма истории по C кластерам каталога (k-means по эмбеддингам товаров).
Выдачи из распределения S (ŵ₁ или настоящего w — половина «отбор»):
    top-50 по S; CE-оптимум v (scripts/synthetic_ce_opt.py); MSE-оптимум μ_S; идеальный 1 сэмпл (i ~ S,
    50 соседей e_i без истории; точное матожидание по S).
Оценка — ожидаемый Recall@50 = Σ по выдаче: по ŵ₂ («суррогат») и по настоящему w (половина «оценка»).
Плюс обученные модели (latest.pt): SASRec CE и диффузия, 1 сэмпл.
Диагностика ŵ₁ у двухмодальных: доли массы в своих A, B, M и прочих.

    python scripts/synthetic_neighbor_w.py --users 300 --k 200 --reps bag200        # проверка
    python scripts/synthetic_neighbor_w.py --out checkpoints/synthetic_neighbor_w.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from builders import load_model_config            # noqa: E402
from data import build_dataloaders                 # noqa: E402
from synthetic_ce_opt import ce_optimum            # noqa: E402
from synthetic_checks import load                  # noqa: E402
from synthetic_G import K, inclusion_weights       # noqa: E402

N_ANS = 5


def representations(ds: dict, reps: list[str], seed: int) -> dict[str, torch.Tensor]:
    emb = ds['emb']
    hist = np.stack(ds['val']['seq'].to_numpy())                                   # (U, 20)
    out = {}
    for rep in reps:
        if rep == 'mean':
            r = emb[hist].mean(1)
        else:
            C = int(rep[3:])
            labels = KMeans(C, n_init=3, random_state=seed).fit_predict(emb)
            r = np.zeros((len(hist), C))
            np.add.at(r, (np.repeat(np.arange(len(hist)), hist.shape[1]), labels[hist].ravel()), 1.0)
        out[rep] = torch.nn.functional.normalize(torch.tensor(r, dtype=torch.float32), dim=1)
    return out


def neighbor_w(nbr: torch.Tensor, targets: torch.Tensor, n_items: int, hm: torch.Tensor) -> torch.Tensor:
    """nbr (U, m) индексы соседей → ŵ (U, N) по их ответам, история пользователя обнулена."""
    t = targets[nbr].reshape(nbr.shape[0], -1)                                     # (U, m·5)
    w = torch.zeros(nbr.shape[0], n_items, device=nbr.device).scatter_add_(1, t, torch.ones_like(t, dtype=torch.float))
    return (w / (N_ANS * nbr.shape[1])).masked_fill(hm, 0)


def rankings(S: torch.Tensor, E: torch.Tensor, hm: torch.Tensor, nb: torch.Tensor) -> dict:
    """Выдачи из распределения S (U, N): индексы top-50 и, для 1 сэмпла, функция оценки."""
    out = {'top-50 по S': S.masked_fill(hm, -torch.inf).topk(K, 1).indices}
    sn = S / S.sum(1, keepdim=True).clamp(min=1e-12)
    v = torch.cat([ce_optimum(E, sn[i:i + 100], hm[i:i + 100], 200, 15)[0] for i in range(0, len(S), 100)])
    out['CE-оптимум'] = (v @ E.T).masked_fill(hm, -torch.inf).topk(K, 1).indices
    out['MSE-оптимум'] = ((sn @ E) @ E.T).masked_fill(hm, -torch.inf).topk(K, 1).indices
    out['_one'] = (sn, nb)
    return out


def value(rank, T: torch.Tensor, hm: torch.Tensor) -> np.ndarray:
    """Ожидаемый Recall@50 выдачи по распределению T; для 1 сэмпла — точное матожидание по S."""
    if not isinstance(rank, tuple):
        return T.gather(1, rank).sum(1).cpu().numpy()
    sn, nb = rank
    vals = []
    for u in range(len(T)):
        sup = torch.nonzero(sn[u] > 0)[:, 0]
        lists = nb[sup]                                                            # (s, 70)
        keep = ~hm[u][lists]
        keep &= keep.cumsum(1) <= K                                                # первые 50 не из истории
        vals.append(float((sn[u, sup] * (T[u][lists] * keep).sum(1)).sum()))
    return np.array(vals)


def run(data: str, args, dev) -> list[dict]:
    t0 = time.time()
    ds = load(ROOT / 'data/processed' / data)
    U_all = len(ds['val'])
    E = torch.tensor(ds['emb'], device=dev)
    nb = (E @ E.T).topk(K + 20, 1).indices                                         # соседи товара (с ним самим)
    targets = torch.tensor(np.stack(ds['val']['targets'].to_numpy()), device=dev)
    reps = representations(ds, args.reps, args.seed)
    q = np.arange(args.users)                                                      # пользователи-запросы
    sub = dict(ds, users=ds['users'].iloc[q].reset_index(drop=True), val=ds['val'].iloc[q].reset_index(drop=True))
    Wsel, Wev = inclusion_weights(sub, args.sims, dev, args.seed)
    hist = torch.tensor(np.stack(sub['val']['seq'].to_numpy()), device=dev)
    hm = torch.zeros(Wsel.shape, dtype=torch.bool, device=dev).scatter_(1, hist, True)
    Wsel, Wev = Wsel.masked_fill(hm, 0), Wev.masked_fill(hm, 0)
    kind = sub['users']['kind'].to_numpy()
    groups = {'двухмод.': kind == 'bimodal', 'одномод.': kind == 'unimodal'}
    cl = torch.tensor(ds['items']['cluster'].to_numpy(), device=dev)
    a = torch.tensor([c[0] for c in sub['users']['clusters']], device=dev)
    b = torch.tensor([c[1] if len(c) > 1 else -1 for c in sub['users']['clusters']], device=dev)

    # обученные модели (latest.pt)
    name = data.replace('synthetic_', '')
    model_top = {}
    for label, cfg_name in (('SASRec CE', f'sasrec_text_{name}'), ('диффузия, 1 сэмпл', f'cosmos_{name}')):
        spec, cfg = load_model_config(ROOT / f'configs/synthetic/{cfg_name}.yaml')
        m = spec.build(cfg).to(dev)
        m.load_state_dict(torch.load(Path(cfg.output.dir) / cfg.output.run_name / 'latest.pt', map_location=dev)['model_state'])
        m.eval()
        loader = build_dataloaders(cfg.data.data_dir, batch_size=args.users, num_workers=0, seq_len=cfg.data.max_seq_len,
                                   padding_idx=cfg.data.padding_idx, splits=('val',))['val']
        bt = next(iter(loader))
        h, mk = bt['history'].to(dev), bt['mask'].to(dev)
        with torch.no_grad():
            if label == 'SASRec CE':
                s = m._ce_logits(m(h, mk)).float()
            else:
                torch.manual_seed(args.seed)
                s = m.sample(m.encode_history(h, mk), cfg.eval.num_sample_steps) @ m.items.table.T
        model_top[label] = s.masked_fill(hm, -torch.inf).topk(K, 1).indices

    rows = []
    def add(rep, k, src, method, vs, vt, extra=None):
        for g, sel in groups.items():
            row = {'данные': name, 'сходство': rep, 'k': k, 'источник выдачи': src, 'выдача': method, 'группа': g,
                   'по ŵ₂': np.nanmean(vs[sel]) if vs is not None else np.nan, 'по настоящему w': np.nanmean(vt[sel])}
            if extra is not None:
                row.update({key: np.nanmean(val[sel]) for key, val in extra.items()})
            rows.append(row)

    # эталон: выдачи из настоящего w
    for method, rk in rankings(Wsel, E, hm, nb).items():
        add('—', 0, 'настоящий w', method.replace('_one', 'идеальный 1 сэмпл'), None, value(rk, Wev, hm))
    for label, top in model_top.items():
        add('—', 0, 'модель', label, None, value(top, Wev, hm))

    for rep, R in reps.items():
        R = R.to(dev)
        sim = R[q] @ R.T
        sim[torch.arange(len(q)), torch.tensor(q, device=dev)] = -torch.inf           # без себя
        order = sim.topk(max(args.k), 1).indices
        for k in args.k:
            nbr = order[:, :k]
            w1, w2 = neighbor_w(nbr[:, 0::2], targets, E.shape[0], hm), neighbor_w(nbr[:, 1::2], targets, E.shape[0], hm)
            mass = w1 / w1.sum(1, keepdim=True).clamp(min=1e-12)
            ic = cl[None, :]
            extra = {'ŵ₁ в A': (mass * (ic == a[:, None])).sum(1).cpu().numpy(),
                     'ŵ₁ в B': (mass * (ic == b[:, None])).sum(1).cpu().numpy(),
                     'ŵ₁ в M': (mass * (ic == (b + 1)[:, None]) * (b[:, None] >= 0)).sum(1).cpu().numpy(),
                     'TV(ŵ₂, w)': (0.5 * (w2 / w2.sum(1, keepdim=True).clamp(min=1e-12)
                                          - Wev / Wev.sum(1, keepdim=True)).abs().sum(1)).cpu().numpy()}
            for method, rk in rankings(w1, E, hm, nb).items():
                add(rep, k, 'ŵ₁', method.replace('_one', 'идеальный 1 сэмпл'), value(rk, w2, hm), value(rk, Wev, hm),
                    extra if method == 'top-50 по S' else None)
            for label, top in model_top.items():
                add(rep, k, 'модель', label, value(top, w2, hm), value(top, Wev, hm))
            print(f'  {name}: {rep}, k={k}, {time.time() - t0:.0f} с', flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', nargs='+', default=['synthetic_between', 'synthetic_between_center',
                                                   'synthetic_between_itemw1.5'])
    ap.add_argument('--reps', nargs='+', default=['mean', 'bag40', 'bag200'])
    ap.add_argument('--k', nargs='+', type=int, default=[50, 200, 1000])
    ap.add_argument('--users', type=int, default=1000, help='первые N пользователей val — запросы')
    ap.add_argument('--sims', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    os.chdir(ROOT)
    dev = torch.device('cuda')
    df = pd.DataFrame([r for d in args.data for r in run(d, args, dev)])
    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 20)
    pd.set_option('display.max_rows', 500)
    print(df.round(3).to_string(index=False))
    if args.out:
        df.to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
