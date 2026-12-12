"""
Books val: обученные модели, оценённые на распределении «по соседям» вместо реальных ответов.

Распределение — как в scripts/val_ce_vs_sample_knn.py: k ближайших пользователей val по истории (мешок кластеров
k-means --sim-k, TF-IDF, косинус; сам пользователь исключён), их ответы в val (--source val) или последние 5 книг
до отсечки (--source last5), сглаженные r ближайшими книгами в полном пространстве Qwen; каждый сосед с весом 1/k.
Пользователи — те же 1000, что в val_ce_vs_sample_knn.py и books_diffusion_p.py.

Метрика — ожидаемый Recall@50 по этому распределению: R = Σ_{i ∈ выдача} p_i, в долях от V* (сумма 50 наибольших p_i).
Выдачи:
  SASRec                       — top-50 по model.retrieval_metric (--sasrec-config, --sasrec-checkpoint);
  COSMOS, 1 сэмпл              — 50 ближайших к непрерывному сэмплу по dot / cosine / l2, среднее по --samples сэмплам;
  COSMOS, 10 сэмплов × 5       — как eval COSMOS: первые 10 сэмплов по 5 ближайших, без повторов;
  COSMOS, частоты (M = 10⁴)    — 50 книг с наибольшим счётчиком из npz books_diffusion_p.py (--p, округление l2).

    python scripts/val_models_on_knn_p.py \
        --cosmos-checkpoint best.pt --p checkpoints/books_temporal/cosmos_text_z_mse/diffusion_p_best_M10000.npz
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from builders import load_model_config                                        # noqa: E402
from data import build_dataloaders                                             # noqa: E402
from models.dreamrec import retrieve                                           # noqa: E402
from train import EVAL_SEED, seeded                                            # noqa: E402
from val_ce_vs_sample_diffp import dense_p                                     # noqa: E402
from val_ce_vs_sample import build_w                                           # noqa: E402
from val_ce_vs_sample_knn import build_p, history_vectors                      # noqa: E402

F = torch.nn.functional
METRICS = ('dot', 'cosine', 'l2')
K_TOP = 50


def pick_users(T: list, n: int, seed: int, select: str) -> np.ndarray:
    """Строки val. all — как в val_ce_vs_sample_knn.py и books_diffusion_p.py; multi — пользователи с ≥ 2 ответами,
    как основная группа val_ce_vs_sample.py (тот же первый вызов генератора)."""
    rng = np.random.default_rng(seed)
    if select == 'multi':
        idx = np.flatnonzero([len(t) >= 2 for t in T])
        return idx[rng.choice(len(idx), min(n, len(idx)), replace=False)]
    return rng.choice(len(T), min(n, len(T)), replace=False)


def load(config: str, checkpoint: str, dev):
    spec, cfg = load_model_config(Path(config).resolve())
    model = spec.build(cfg).to(dev)
    if checkpoint == 'random':                                    # только проверка кода
        return model.eval(), cfg, 'случайная инициализация'
    ck = torch.load(Path(cfg.output.dir) / cfg.output.run_name / checkpoint, map_location=dev)
    model.load_state_dict(ck['model_state'])
    model.eval()
    return model, cfg, ck.get('epoch', '?')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sasrec-config', default='configs/books_temporal/sasrec_text_std_cosine.yaml')
    ap.add_argument('--sasrec-checkpoint', default='latest.pt')
    ap.add_argument('--cosmos-config', default='configs/books_temporal/cosmos_text_z_mse.yaml')
    ap.add_argument('--cosmos-checkpoint', default='best.pt')
    ap.add_argument('--p', type=Path, help='npz из books_diffusion_p.py для выдачи по частотам (того же чекпойнта COSMOS)')
    ap.add_argument('--samples', type=int, default=20)
    ap.add_argument('--num-steps', type=int)
    ap.add_argument('--truth', choices=['knn', 'own'], default='knn',
                    help='knn — распределение по соседям; own — смесь r-окрестностей собственных ответов '
                         '(как scripts/val_ce_vs_sample.py)')
    ap.add_argument('--source', choices=['val', 'last5'], default='val', help='только --truth knn')
    ap.add_argument('--ks', type=int, nargs='+', default=[50, 200], help='только --truth knn')
    ap.add_argument('--rs', type=int, nargs='+', help='по умолчанию 1 5 25 (knn) или 5 25 100 500 (own)')
    ap.add_argument('--users', type=int, default=1000)
    ap.add_argument('--select', choices=['all', 'multi'],
                    help='all — любые пользователи val; multi — с ≥ 2 ответами, как в val_ce_vs_sample.py; '
                         'по умолчанию all для knn и multi для own')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sim-k', type=int, default=500)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.chdir(ROOT)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    sas, sas_cfg, sas_ep = load(args.sasrec_config, args.sasrec_checkpoint, dev)
    cos, cos_cfg, cos_ep = load(args.cosmos_config, args.cosmos_checkpoint, dev)
    num_steps = args.num_steps or cos_cfg.eval.num_sample_steps
    print(f'SASRec {sas_cfg.output.run_name}/{args.sasrec_checkpoint} (эпоха {sas_ep}), ретривал {sas_cfg.model.retrieval_metric}; '
          f'COSMOS {cos_cfg.output.run_name}/{args.cosmos_checkpoint} (эпоха {cos_ep}), сэмплов {args.samples}, шагов {num_steps}',
          flush=True)

    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    seqs = list(val['seq'])
    T = [np.asarray(t) for t in val['targets']]
    src = T if args.source == 'val' else [np.asarray(s)[-5:] for s in seqs]
    rs = args.rs or ([1, 5, 25] if args.truth == 'knn' else [5, 25, 100, 500])
    users = pick_users(T, args.users, args.seed, args.select or ('all' if args.truth == 'knn' else 'multi'))
    z = np.load(args.p) if args.p else None
    if z is not None and not (len(z['users']) == len(users) and (z['users'] == users).all()):
        print(f'{args.p}: в npz другие пользователи — выдача по частотам пропущена '
              f'(books_diffusion_p.py с тем же --select)', flush=True)
        z = None

    E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                     dtype=torch.float32, device=dev)
    N = E.shape[0]
    Xfull = F.normalize(E - E.mean(0), dim=1)
    if args.truth == 'knn':
        lab = np.load(ROOT / f'checkpoints/books_kmeans_c{args.sim_k}.npy')
        Hv = torch.as_tensor(history_vectors(seqs, lab, args.sim_k), device=dev)
        ut = torch.as_tensor(users, device=dev)
        sim = Hv[ut] @ Hv.T
        sim[torch.arange(len(users), device=dev), ut] = -2
        knn = sim.topk(max(args.ks), 1).indices.cpu().numpy()
        need = np.unique(np.concatenate([src[n] for n in knn.ravel()]))
        grid = [(k, r) for k in args.ks for r in rs]
    else:
        need = np.unique(np.concatenate([T[u] for u in users]))
        grid = [('—', r) for r in rs]
    pos = {int(x): i for i, x in enumerate(need)}
    nt = torch.as_tensor(need, device=dev)
    nbr = torch.cat([(Xfull[nt[s:s + 1024]] @ Xfull.T).topk(max(rs), 1).indices for s in range(0, len(need), 1024)])

    ds = build_dataloaders(cos_cfg.data.data_dir, batch_size=1, num_workers=0, seq_len=cos_cfg.data.max_seq_len,
                           padding_idx=cos_cfg.data.padding_idx, splits=('val',), pin_memory=False)['val'].dataset
    loader = DataLoader(Subset(ds, users.tolist()), batch_size=args.bs, shuffle=False)
    items = cos.items.table
    S = args.samples

    rows = []
    start = 0
    with torch.no_grad(), seeded(EVAL_SEED, dev):
        for batch in loader:
            history, mask = batch['history'].to(dev), batch['mask'].to(dev)
            B = history.shape[0]
            sl = np.arange(start, start + B)
            # выдачи моделей: name → (B, L) или (S, B, L)
            tops = {'SASRec': retrieve(sas(history, mask), sas._item_table(), sas_cfg.model.retrieval_metric, K_TOP)}
            x = cos.sample_many(history, mask, S, num_steps).float().reshape(S * B, -1)
            for m in METRICS:
                t = retrieve(x, items, m, K_TOP).view(S, B, K_TOP)
                tops[f'COSMOS, 1 сэмпл ({m})'] = t
                tops[f'COSMOS, 10 сэмплов × 5 ({m})'] = t[:min(10, S), :, :5].permute(1, 0, 2).reshape(B, -1)
            if z is not None:
                tops['COSMOS, частоты M = 10⁴ (l2)'] = dense_p(z, 'l2', sl, N, dev).topk(K_TOP, 1).indices
            for k, r in grid:
                    W = (build_p(knn[sl, :k], src, nbr, pos, r, N, dev) if args.truth == 'knn'
                         else build_w(nbr, pos, [T[u] for u in users[sl]], r, N))
                    vstar = W.topk(K_TOP, 1).values.sum(1)
                    row = {}
                    for name, t in tops.items():
                        if t.dim() == 3:                                               # по сэмплам → среднее
                            R = torch.stack([W.gather(1, t[j]).sum(1) for j in range(S)]).mean(0)
                        else:
                            sel = torch.zeros_like(W, dtype=torch.bool).scatter_(1, t, True)   # без повторов
                            R = (W * sel).sum(1)
                        row[name] = R
                    for b in range(B):
                        rows.append({'k': k, 'r': r, 'польз.': int(users[sl[b]]), 'V*': vstar[b].item(),
                                     **{n: v[b].item() for n, v in row.items()}})
            start += B
            print(f'  {start}/{len(users)}', flush=True)

    df = pd.DataFrame(rows)
    out = args.out or ROOT / f'checkpoints/books_models_on_{args.truth}_p_{Path(args.cosmos_checkpoint).stem}.csv'
    df.to_csv(out, index=False)
    names = [c for c in df.columns if c not in ('k', 'r', 'польз.', 'V*')]
    g = df.groupby(['k', 'r'])
    tab = pd.DataFrame({'V*, %': g['V*'].mean() * 100,
                        **{n: g.apply(lambda x: (x[n] / x['V*']).mean() * 100) for n in names}})
    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 30)
    what = f'по соседям ({args.source})' if args.truth == 'knn' else 'r-окрестности собственных ответов'
    print(f'\nОжидаемый Recall@50 по распределению: {what}; {len(users)} польз.; % от V*')
    print(tab.round(1).T.to_string())
    print(f'→ {out}')


if __name__ == '__main__':
    main()
