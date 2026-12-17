"""
Насколько похожи сэмплы одного пользователя у генеративных моделей (sample_many): первые --users пользователей test
(scripts/truth_split.py), --samples сэмплов на пользователя, выдача сэмпла — 50 ближайших книг по model.retrieval_metric.

    общих в top-50 / top-10 — доля общих книг у двух выдач одного пользователя, среднее по парам сэмплов,
                              затем по пользователям; рядом — то же у разных пользователей (соседний в списке);
    разных книг в S × 50    — размер объединения S выдач (от 50 — все одинаковы, до 50·S — не пересекаются).
Эталоны (--reference): выдачи — 50 ближайших (S_1024) к настоящим будущим книгам пользователя (пересечения, ≥ 2 ответов)
и к 10 последним книгам истории (все три метрики).

    python scripts/sample_diversity.py --models configs/books_temporal/diffurec_text_s1024.yaml:best.pt \\
        configs/books_temporal/dreamrec_text_s1024.yaml:best.pt configs/books_temporal/cosmos_text_s1024_mse.yaml:best.pt \\
        --reference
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

from eval_test import load                                  # noqa: E402
from models.dreamrec import retrieve                        # noqa: E402
from teacher_calibrate import batches                       # noqa: E402
from train import EVAL_SEED, seeded                         # noqa: E402
from truths import test_users                               # noqa: E402


def pair_overlap(T: torch.Tensor, k: int) -> torch.Tensor:
    """T (S, U, 50) → (U,): средняя по парам сэмплов доля общих книг в top-k."""
    S = T.shape[0]
    out = []
    for i in range(S):
        for j in range(i + 1, S):
            out.append((T[i, :, :k, None] == T[j, :, None, :k]).any(-1).float().mean(1))
    return torch.stack(out).mean(0)


def summary(name: str, T: torch.Tensor) -> dict:
    """T (S, U, 50) — выдачи; соседние пользователи списка — для сравнения «разные пользователи»."""
    U = T.shape[1]
    se = lambda x: 1.96 * float(x.float().std()) / len(x) ** 0.5
    o50, o10 = pair_overlap(T, 50), pair_overlap(T, 10)
    d = torch.tensor([len(T[:, u].unique()) for u in range(U)], dtype=torch.float)
    other = T[0].roll(1, 0)
    return {'модель': name, 'пользователей': U, 'сэмплов': T.shape[0],
            'общих в top-50, %': 100 * float(o50.mean()), '±50': 100 * se(o50),
            'общих в top-10, %': 100 * float(o10.mean()), '±10': 100 * se(o10),
            f'разных книг в {T.shape[0]}×50': float(d.mean()), '±д': se(d),
            'top-50, разные польз., %': 100 * float((T[0][:, :, None] == other[:, None, :]).any(-1).float().mean()),
            'top-10, разные польз., %': 100 * float((T[0][:, :10, None] == other[:, None, :10]).any(-1).float().mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='*', default=[], help='конфиг[:чекпойнт] генеративных моделей')
    ap.add_argument('--users', type=int, default=5000)
    ap.add_argument('--samples', type=int, default=10)
    ap.add_argument('--bs', type=int, default=100)
    ap.add_argument('--reference', action='store_true', help='эталоны по настоящим книгам пользователя')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.chdir(ROOT)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    users = test_users(args.users)
    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df').iloc[users].reset_index(drop=True)

    rows = []
    for spec in args.models:
        model, cfg, label = load(spec, dev)
        items = model.items.table.float()
        tops = []
        with seeded(EVAL_SEED, dev):
            for b in batches(val, cfg.data.max_seq_len, cfg.data.padding_idx, args.bs, 'targets', dev):
                X = model.sample_many(b['history'], b['mask'], args.samples,
                                      getattr(cfg.eval, 'num_sample_steps', None)).float()             # (S, B, d)
                tops.append(torch.stack([retrieve(x, items, model.retrieval_metric, 50) for x in X]).cpu())
        rows.append(summary(label, torch.cat(tops, 1)))
        print(f'{label}: готово', flush=True)
        del model
        torch.cuda.empty_cache()

    if args.reference:                                       # 50 ближайших в S_1024 к настоящим книгам
        E = torch.tensor(np.asarray(pd.read_pickle(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle')),
                         dtype=torch.float32, device=dev)
        E = F.normalize(E - E.mean(0), dim=1)
        near = lambda b: (E[torch.as_tensor(np.asarray(b), device=dev)] @ E.T).topk(50, 1).indices.cpu()
        ans = [np.unique([x for x in t if x >= 0]) for t in val['targets']]
        ans = [a for a in ans if len(a) >= 2]
        o50 = [float(pair_overlap(near(a)[:, None], 50)) for a in ans]
        o10 = [float(pair_overlap(near(a)[:, None], 10)) for a in ans]
        se = lambda x: 1.96 * np.std(x) / len(x) ** 0.5
        rows.append({'модель': 'эталон: настоящие будущие книги (≥ 2)', 'пользователей': len(ans),
                     'общих в top-50, %': 100 * np.mean(o50), '±50': 100 * se(o50),
                     'общих в top-10, %': 100 * np.mean(o10), '±10': 100 * se(o10)})
        last = [pd.unique(np.asarray(s))[-10:] for s in val['seq']]
        last = [x for x in last if len(x) == 10]
        T = torch.stack([near(x) for x in last], 1)                                           # (10, U, 50)
        r = summary('эталон: 10 последних книг истории', T)
        r.pop('top-50, разные польз., %'), r.pop('top-10, разные польз., %')
        rows.append(r)

    df = pd.DataFrame(rows).set_index('модель')
    pd.set_option('display.width', 250)
    print(df.round(2).to_string())
    out = args.out or ROOT / f'checkpoints/books_truth/sample_diversity_test{args.users}.csv'
    df.to_csv(out)
    print(f'→ {out}')


if __name__ == '__main__':
    main()
