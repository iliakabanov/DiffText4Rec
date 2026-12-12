"""
Books val: насколько правдоподобные кластеры (темы) выдаёт диффузия и связаны ли они с историей пользователя.

Для каждого пользователя (те же 1000, что в books_diffusion_p.py) строится распределение по кластерам k-means
(--ks, по умолчанию 50 и 200) у нескольких источников:
  диффузия <чекпойнт>  — p̂ по 10⁴ сэмплам (books_diffusion_p.py, округление l2), масса по кластерам;
  SASRec               — softmax(cos/τ) по всему каталогу (configs/books_temporal/sasrec_text_std_cosine.yaml, best.pt);
  соседи (честно)      — 200 соседей по истории, их последние 5 книг до отсечки, сглаживание r = 5;
  соседи (подглядывание) — 200 соседей, их ответы в val, r = 1 (тот же будущий период — ориентир сверху);
  история              — доли кластеров в истории самого пользователя;
  популярность         — доли кластеров во всех историях val (одна для всех).
Ответ — кластеры реальных ответов пользователя.

Метрики (средние по пользователям):
  P(кластер ответа)    — средняя по ответам вероятность кластера ответа = доля попаданий, если сэмплировать кластер;
     отдельно для ответов из кластеров истории (старые интересы) и из новых кластеров (новые интересы);
  ответ в top-5        — доля ответов, чей кластер среди 5 самых вероятных;
  масса в истории      — суммарная вероятность кластеров, встречавшихся в истории;
  cos с историей       — косинус распределения по кластерам с распределением истории;
  эфф. число кластеров — exp(энтропия).

    python scripts/val_diffusion_clusters.py --p best=<diffusion_p_best_M10000.npz> --p latest=<...latest...npz>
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
from val_ce_vs_sample_diffp import dense_p                                     # noqa: E402
from val_ce_vs_sample_knn import build_p, history_vectors                      # noqa: E402

F = torch.nn.functional


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--p', nargs='+', required=True, help='имя=путь к npz из books_diffusion_p.py')
    ap.add_argument('--rounding', default='l2')
    ap.add_argument('--ks', type=int, nargs='*', default=[50, 200])
    ap.add_argument('--genres', action='store_true', help='ещё и жанры DeepSeek (data/processed/books_llm/books.jsonl)')
    ap.add_argument('--books', action='store_true', help='ещё и уровень книг: P(сам ответ)')
    ap.add_argument('--sasrec-config', default='configs/books_temporal/sasrec_text_std_cosine.yaml')
    ap.add_argument('--sasrec-checkpoint', default='best.pt')
    ap.add_argument('--knn', type=int, default=200)
    ap.add_argument('--sim-k', type=int, default=500)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--out', type=Path, default=ROOT / 'checkpoints/books_diffusion_clusters.csv')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.chdir(ROOT)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    diff = {}
    for spec_ in args.p:
        name, path = spec_.split('=', 1)
        diff[f'диффузия {name}'] = np.load(path)
    users = next(iter(diff.values()))['users']
    for name, z in diff.items():
        assert (z['users'] == users).all(), f'{name}: другие пользователи'

    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
    seqs = list(val['seq'])
    T = [np.asarray(t) for t in val['targets']]
    U = len(T)
    E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                     dtype=torch.float32, device=dev)
    N = E.shape[0]

    # --- SASRec: softmax по каталогу
    spec, cfg = load_model_config(Path(args.sasrec_config).resolve())
    sas = spec.build(cfg).to(dev)
    ck = torch.load(Path(cfg.output.dir) / cfg.output.run_name / args.sasrec_checkpoint, map_location=dev)
    sas.load_state_dict(ck['model_state'])
    sas.eval()
    ds = build_dataloaders(cfg.data.data_dir, batch_size=1, num_workers=0, seq_len=cfg.data.max_seq_len,
                           padding_idx=cfg.data.padding_idx, splits=('val',), pin_memory=False)['val'].dataset
    sas_loader = DataLoader(Subset(ds, users.tolist()), batch_size=args.bs, shuffle=False)
    print(f'SASRec {cfg.output.run_name}/{args.sasrec_checkpoint} (эпоха {ck.get("epoch", "?")}), τ = {sas.temperature}', flush=True)

    # --- соседи
    lab_sim = np.load(ROOT / f'checkpoints/books_kmeans_c{args.sim_k}.npy')
    Hv = torch.as_tensor(history_vectors(seqs, lab_sim, args.sim_k), device=dev)
    ut = torch.as_tensor(users, device=dev)
    sim = Hv[ut] @ Hv.T
    sim[torch.arange(len(users), device=dev), ut] = -2
    knn = sim.topk(args.knn, 1).indices.cpu().numpy()
    last5 = [np.asarray(s)[-5:] for s in seqs]
    Xfull = F.normalize(E - E.mean(0), dim=1)
    need = np.unique(np.concatenate([np.concatenate([src[n] for n in knn.ravel()]) for src in (T, last5)]))
    pos = {int(x): i for i, x in enumerate(need)}
    nt = torch.as_tensor(need, device=dev)
    nbr = torch.cat([(Xfull[nt[s:s + 1024]] @ Xfull.T).topk(5, 1).indices for s in range(0, len(need), 1024)])

    levels = [(f'k-means {k}', np.load(ROOT / f'checkpoints/books_kmeans_c{k}.npy'), k) for k in args.ks]
    if args.genres:
        import json
        items = pd.read_parquet(ROOT / 'data/processed/books/items.parquet', columns=['parent_asin'])
        genre = {}
        with open(ROOT / 'data/processed/books_llm/books.jsonl', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                genre[r['parent_asin']] = r.get('genre') or 'unknown'
        codes, names = pd.factorize(items['parent_asin'].map(genre).fillna('unknown'))
        levels.append(('жанр DeepSeek', codes.astype(np.int64), len(names)))
    if args.books:
        levels.append(('книга', np.arange(N, dtype=np.int64), N))                 # P(тема ответа) = P(сам ответ)
    from data import new_item_mask
    new_item = new_item_mask(cfg.data.data_dir, N).to(dev)                        # книги, которых нет в train

    rows = []
    for level, lab_np, k in levels:
        lab = torch.as_tensor(lab_np, device=dev)
        to_cl = lambda W: torch.zeros(W.shape[0], k, device=dev).index_add_(1, lab, W)
        pop = torch.as_tensor(np.bincount(np.concatenate([lab_np[np.asarray(s)] for s in seqs]), minlength=k),
                              dtype=torch.float32, device=dev)
        pop /= pop.sum()
        acc: dict[str, list] = {}
        sas_iter = iter(sas_loader)
        for s in range(0, len(users), args.bs):
            sl = np.arange(s, min(s + args.bs, len(users)))
            B = len(sl)
            # распределения по кластерам (B, k)
            dists = {name: to_cl(dense_p(z, args.rounding, sl, N, dev)) for name, z in diff.items()}
            batch = next(sas_iter)
            with torch.no_grad():
                h = sas(batch['history'].to(dev), batch['mask'].to(dev))
                dists['SASRec'] = to_cl((sas._ce_logits(h).float() / sas.temperature).softmax(1))
            dists['соседи (честно)'] = to_cl(build_p(knn[sl], last5, nbr, pos, 5, N, dev))
            dists['соседи (подглядывание)'] = to_cl(build_p(knn[sl], T, nbr, pos, 1, N, dev))
            hist = torch.zeros(B, k, device=dev)
            for b, j in enumerate(sl):
                hist[b].index_add_(0, lab[torch.as_tensor(np.asarray(seqs[users[j]]), device=dev)],
                                   torch.ones(len(seqs[users[j]]), device=dev))
            hist /= hist.sum(1, keepdim=True)
            dists['история'] = hist
            dists['популярность'] = pop[None].expand(B, -1)
            in_hist = hist > 0
            for name, q in dists.items():
                top5 = q.topk(5, 1).indices
                for b, j in enumerate(sl):
                    ta = torch.as_tensor(T[users[j]], device=dev)
                    ca = lab[ta]                                                     # кластеры ответов
                    pa = q[b, ca]
                    old = in_hist[b, ca]
                    nw = new_item[ta]
                    acc.setdefault(name, []).append([
                        pa.mean().item(),
                        pa[old].mean().item() if old.any() else np.nan,
                        pa[~old].mean().item() if (~old).any() else np.nan,
                        pa[~nw].mean().item() if (~nw).any() else np.nan,
                        pa[nw].mean().item() if nw.any() else np.nan,
                        (pa > 0).float().mean().item(),
                        torch.isin(ca, top5[b]).float().mean().item(),
                        q[b, in_hist[b]].sum().item(),
                        F.cosine_similarity(q[b], hist[b], dim=0).item(),
                        torch.exp(-(q[b] * q[b].clamp(min=1e-12).log()).sum()).item()])
        cols = ['P(кластер ответа)', '… старые интересы', '… новые интересы', '… ответ — книга из train',
                '… ответ — новая книга', 'P > 0', 'ответ в top-5', 'масса в истории', 'cos с историей',
                'эфф. число кластеров']
        for name, a in acc.items():
            a = np.asarray(a)
            rows.append({'темы': level, 'источник': name, **{c: np.nanmean(a[:, i]) for i, c in enumerate(cols)}})
        ans_old = np.mean([np.isin(lab_np[T[u]], lab_np[np.asarray(seqs[u])]).mean() for u in users])
        print(f'{level} ({k} тем): доля ответов из тем истории (у этих пользователей) {ans_old:.1%}', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    for level, x in df.groupby('темы', sort=False):
        print(f'\n=== {level}')
        print(x.drop(columns='темы').set_index('источник').round(3).to_string())


if __name__ == '__main__':
    main()
