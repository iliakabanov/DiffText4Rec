"""
Учитель — ансамбль SASRec с ID (scripts/teacher_configs.py, сиды лучшей конфигурации): калибровка, проверки и
третья «истина» p_T для пользователей test (сплит scripts/truth_split.py, data/processed/books_truth).

Всё на тёплом каталоге (товары train), в fp32. Логиты ансамбля — среднее логитов (dot) моделей по тёплым товарам.
  val-select (val_data.df)  — качество: каждая модель, ансамбль, популярность среди тёплых, текстовый SASRec (выдача
                      только среди тёплых); NDCG@20 (основная), Recall@50.
  val-calib (calib_data.df) — температура τ: p = softmax(логиты / τ), минимум NLL тёплых ответов с весом 1/|F| на ответ
                      (сумма по пользователю = 1); для сравнения τ только по первому ответу. Проверки при τ:
                      средняя масса top-50 против Recall@50; таблица надёжности (корзины по p: предсказанная масса
                      против доли ответов, вес 1/|F|); кривая покрытия — доля ответов в top-M, M₅₀ / M₈₀ / M₉₅ —
                      наименьшее M, при котором доля ≥ 50 / 80 / 95 %.
  test (первые --users)    — логиты ансамбля по тёплым товарам → npz (p_T = softmax(логиты / τ), см. load_teacher_p);
                      ответы для p_T не нужны; метрики учителя на тёплых ответах тех, у кого они есть, только записываются.

    python scripts/teacher_calibrate.py --runs configs/books_truth/teacher_<лучшая>_s42.yaml \\
        configs/books_truth/teacher_<лучшая>_s43.yaml configs/books_truth/teacher_<лучшая>_s44.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from evaluate import set_metrics            # noqa: E402
from truth_tables import load_model         # noqa: E402

F = torch.nn.functional
DATA = ROOT / 'data/processed/books_truth'
COVER = (0.5, 0.8, 0.95)


def batches(df: pd.DataFrame, seq_len: int, pad: int, bs: int, targets_col: str | None, dev):
    """Как data.ATGDataset: последние seq_len товаров истории, паддинг слева; ответы дополнены −1."""
    for s in range(0, len(df), bs):
        part = df.iloc[s:s + bs]
        n = np.minimum(part['len_seq'].to_numpy(), seq_len)
        hist = np.full((len(part), seq_len), pad, dtype=np.int64)
        for i, (seq, k) in enumerate(zip(part['seq'], n)):
            hist[i, seq_len - k:] = np.asarray(seq, dtype=np.int64)[-k:]
        mask = (np.arange(seq_len)[None] >= (seq_len - n)[:, None]).astype(np.float32)
        out = {'history': torch.as_tensor(hist, device=dev), 'mask': torch.as_tensor(mask, device=dev)}
        if targets_col:
            T = part[targets_col].tolist()
            tg = np.full((len(part), max(1, max(map(len, T)))), -1, dtype=np.int64)
            for i, t in enumerate(T):
                tg[i, :len(t)] = t
            out['targets'] = torch.as_tensor(tg, device=dev)
        yield out


class Ensemble:
    def __init__(self, runs: list[str], ckpt: str, warm: torch.Tensor, dev):
        self.models = []
        for r in runs:
            m, cfg, ep = load_model(r, ckpt, dev)
            print(f'  {cfg.output.run_name}: эпоха {ep}', flush=True)
            self.models.append(m)
        self.seq_len, self.pad = cfg.data.max_seq_len, cfg.data.padding_idx
        self.warm_ids = warm.nonzero().squeeze(1)

    @torch.no_grad()
    def logits(self, b) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """→ (среднее, по моделям) логитов (B, W) по тёплым товарам."""
        each = [m._logits(m(b['history'], b['mask']))[:, self.warm_ids].float() for m in self.models]
        return torch.stack(each).mean(0), each


def to_warm(targets: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Ответы (B, T) в номерах каталога → номера среди тёплых (−1 сохраняется)."""
    return torch.where(targets >= 0, pos[targets.clamp(min=0)], targets)


def metrics(scores: torch.Tensor, targets_w: torch.Tensor) -> dict:
    top = scores.topk(50, 1).indices
    return {**set_metrics(top, targets_w, 20), **set_metrics(top, targets_w, 50)}


def avg(rows: list[tuple[dict, int]]) -> dict:
    n = sum(k for _, k in rows)
    return {key: sum(d[key] * k for d, k in rows) / n for key in rows[0][0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True, help='конфиги моделей ансамбля')
    ap.add_argument('--ckpt', default='best.pt', help='чекпойнт; random — только проверка кода')
    ap.add_argument('--text-sasrec', default='configs/books_temporal/sasrec_text_std_cosine.yaml:latest.pt')
    ap.add_argument('--limit', type=int, default=0, help='только первые N пользователей val-select и val-calib (проверка кода)')
    ap.add_argument('--users', type=int, default=5000, help='логиты для первых N пользователей test; 0 — без них')
    ap.add_argument('--data', type=Path, default=DATA,
                    help='папка с val_data.df / calib_data.df / train_data.df / warm_items.npy (часть: books_truth_fold<f>)')
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--out', type=Path, default=ROOT / 'checkpoints/books_truth/teacher_p.npz')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.chdir(ROOT)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data = args.data if args.data.is_absolute() else ROOT / args.data
    warm = torch.as_tensor(np.load(data / 'warm_items.npy'), device=dev)
    W = int(warm.sum())
    pos = torch.full((warm.shape[0],), -1, dtype=torch.long, device=dev)
    pos[warm] = torch.arange(W, device=dev)
    A = pd.read_pickle(data / 'val_data.df')
    B = pd.read_pickle(data / 'calib_data.df')
    rows_test = np.load(DATA / 'test_rows.npy')[:args.users]                  # первые N test в фиксированном порядке
    E = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df').iloc[rows_test].copy()
    E['val_row'] = rows_test
    wnp = warm.cpu().numpy()
    E['targets_warm'] = [[t for t in ts if wnp[t]] for ts in E['targets']]
    if args.limit:
        A, B = A.iloc[:args.limit], B.iloc[:args.limit]
    print(f'Тёплых товаров {W:,}; val-select {len(A):,}, val-calib {len(B):,}, test {len(E):,}', flush=True)
    print('Ансамбль:', flush=True)
    ens = Ensemble(args.runs, args.ckpt, warm, dev)
    report = {'runs': args.runs, 'ckpt': args.ckpt, 'warm_items': W}

    # ---------------- A: качество ----------------
    train = pd.read_pickle(data / 'train_data.df')
    cnt = np.zeros(warm.shape[0])
    for seq, n in zip(train['seq'], train['len_seq']):
        np.add.at(cnt, np.asarray(seq, dtype=np.int64)[-n:], 1)
    np.add.at(cnt, train['next'].to_numpy(dtype=np.int64), 1)
    g = torch.Generator(device='cpu').manual_seed(0)
    pop = torch.as_tensor(cnt, dtype=torch.float32, device=dev)[ens.warm_ids]
    pop = pop + torch.rand(W, generator=g).to(dev) * 1e-3                       # ничьи — случайно, не по номеру
    names = ['ансамбль', *[f'модель {i}' for i in range(len(ens.models))], 'популярность']
    if args.text_sasrec and args.text_sasrec != 'none':
        cfg_t, _, ck_t = args.text_sasrec.partition(':')
        tm, tcfg, tep = load_model(cfg_t, ck_t or 'latest.pt', dev)
        print(f'Текстовый SASRec: {tcfg.output.run_name}, эпоха {tep}', flush=True)
        names.append('текстовый SASRec')
        tb = batches(A, tcfg.data.max_seq_len, tcfg.data.padding_idx, args.bs, None, dev)
    else:
        tb = iter(lambda: None, 1)                                                 # бесконечный поток None
    res = {k: [] for k in names}
    with torch.no_grad():
        for b, bt in zip(batches(A, ens.seq_len, ens.pad, args.bs, 'targets', dev), tb):
            tw = to_warm(b['targets'], pos)
            mean, each = ens.logits(b)
            n = len(tw)
            res['ансамбль'].append((metrics(mean, tw), n))
            for i, z in enumerate(each):
                res[f'модель {i}'].append((metrics(z, tw), n))
            res['популярность'].append((metrics(pop.expand(n, -1), tw), n))
            if bt is None:
                continue
            h = tm(bt['history'], bt['mask'])
            tab = tm._item_table()
            s = F.normalize(h, dim=-1) @ F.normalize(tab, dim=-1).T if tcfg.model.retrieval_metric == 'cosine' else h @ tab.T
            res['текстовый SASRec'].append((metrics(s[:, ens.warm_ids].float(), tw), n))
    qa = {k: avg(v) for k, v in res.items()}
    report['A'] = qa
    print('\n=== A: качество на тёплом каталоге')
    print(pd.DataFrame(qa).T[['NDCG@20', 'Recall@20', 'Recall@50', 'HR@50']].round(4).to_string())

    # ---------------- B: температура ----------------
    taus = torch.exp(torch.linspace(np.log(0.2), np.log(5.0), 97, device=dev))

    def nll_curve(df, taus):
        tot_all = torch.zeros(len(taus), device=dev)
        tot_first = torch.zeros(len(taus), device=dev)
        n = 0
        with torch.no_grad():
            for b in batches(df, ens.seq_len, ens.pad, args.bs, 'targets', dev):
                z, _ = ens.logits(b)
                tw = to_warm(b['targets'], pos)
                valid = tw >= 0
                za = z.gather(1, tw.clamp(min=0))                                    # (B, T)
                w = valid.float() / valid.sum(1, keepdim=True)
                for j, t in enumerate(taus):
                    lse = (z / t).logsumexp(1, keepdim=True)
                    nll = lse - za / t                                               # (B, T)
                    tot_all[j] += (nll * w).sum()
                    tot_first[j] += nll[:, 0].sum()
                n += len(tw)
        return tot_all / n, tot_first / n

    nll_a, nll_f = nll_curve(B, taus)
    j = int(nll_a.argmin())
    fine = torch.exp(torch.linspace(torch.log(taus[max(j - 1, 0)]), torch.log(taus[min(j + 1, len(taus) - 1)]), 41, device=dev))
    nll_a2, _ = nll_curve(B, fine)
    tau = float(fine[int(nll_a2.argmin())])
    tau_first = float(taus[int(nll_f.argmin())])
    i1 = int((taus - 1).abs().argmin())
    report['B'] = {'tau': tau, 'tau_first_answer': tau_first, 'nll_tau': float(nll_a2.min()),
                   'nll_tau1': float(nll_a[i1]), 'nll_uniform': float(np.log(W))}
    print(f'\n=== B: температура\nτ = {tau:.3f} (NLL {nll_a2.min():.3f}); при τ = 1 NLL {nll_a[i1]:.3f}; '
          f'равномерное {np.log(W):.3f}; τ только по первому ответу = {tau_first:.3f}')
    if j in (0, len(taus) - 1):
        print(f'ВНИМАНИЕ: τ на краю сетки [{taus[0]:.2f}, {taus[-1]:.2f}] — минимум может быть за ней')

    # ---------------- B: проверки при τ ----------------
    edges = torch.tensor([10.0 ** e for e in np.arange(-6, 0.01, 0.5)], device=dev)  # корзины по p
    pred_bin = torch.zeros(len(edges) + 1, device=dev, dtype=torch.float64)
    obs_bin = torch.zeros_like(pred_bin)
    ranks, wts, mass50, rec50 = [], [], [], []
    Ms = torch.tensor([10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, W], device=dev)
    massM = torch.zeros(len(Ms), device=dev, dtype=torch.float64)
    with torch.no_grad():
        for b in batches(B, ens.seq_len, ens.pad, args.bs, 'targets', dev):
            z, _ = ens.logits(b)
            p = (z / tau).softmax(1)
            tw = to_warm(b['targets'], pos)
            valid = tw >= 0
            w = valid.float() / valid.sum(1, keepdim=True)
            ps = p.sort(1, descending=True).values
            cs = ps.cumsum(1)
            massM += cs[:, Ms - 1].sum(0).double()
            mass50.append(cs[:, 49])
            top50 = p.topk(50, 1).indices
            rec50.append(((top50[:, None, :] == tw[:, :, None]).any(2).float() * w).sum(1))
            pa = p.gather(1, tw.clamp(min=0))
            rk = (p[:, None, :] > pa[:, :, None]).sum(2)                             # место ответа (0 — первое)
            ranks.append(rk[valid]); wts.append(w[valid])
            bp = torch.bucketize(p, edges)
            pred_bin.scatter_add_(0, bp.reshape(-1), p.reshape(-1).double())
            ba = torch.bucketize(pa, edges)
            obs_bin.scatter_add_(0, ba[valid], w[valid].double())
    nB = sum(len(x) for x in mass50)
    ranks, wts = torch.cat(ranks), torch.cat(wts)
    order = ranks.argsort()
    cum = wts[order].cumsum(0) / wts.sum()
    cover = {f'M{int(c * 100)}': int(ranks[order][int((cum >= c).nonzero()[0])]) + 1 for c in COVER}
    cov_curve = [(int(M), float(wts[ranks < M].sum() / wts.sum()), float(massM[i] / nB)) for i, M in enumerate(Ms.tolist())]
    report['B'].update({'mass_top50': float(torch.cat(mass50).mean()), 'recall50': float(torch.cat(rec50).sum() / nB),
                        **cover, 'coverage': cov_curve})
    print(f'Масса top-50 в среднем {report["B"]["mass_top50"]:.4f} против Recall@50 (вес 1/|F|) {report["B"]["recall50"]:.4f}')
    print('Покрытие: M | доля ответов в top-M | предсказанная масса top-M')
    for M, c, m in cov_curve:
        print(f'  {M:>6} | {c:.3f} | {m:.3f}')
    print('M по покрытию: ' + ', '.join(f'{k} = {v:,}' for k, v in cover.items()))
    lo = ['< 1e-6'] + [f'{edges[i - 1]:.0e}–{edges[i]:.0e}' for i in range(1, len(edges))] + [f'≥ {edges[-1]:.0e}']
    rel = pd.DataFrame({'корзина p': lo, 'предсказано (доля массы)': (pred_bin / nB).cpu().numpy(),
                        'наблюдено (доля ответов)': (obs_bin / nB).cpu().numpy()})
    rel = rel[(rel.iloc[:, 1] > 0) | (rel.iloc[:, 2] > 0)]
    report['B']['reliability'] = rel.to_dict('records')
    print('Таблица надёжности (на пользователя, сумма по корзинам = 1):')
    print(rel.round(4).to_string(index=False))

    # ---------------- test: p_T ----------------
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.users:                                                           # часть кросс-фиттинга: только τ и отчёт
        args.out.with_suffix('.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'→ {args.out.with_suffix(".json")}')
        return
    logits, rows = [], []
    with torch.no_grad():
        for b in batches(E, ens.seq_len, ens.pad, args.bs, 'targets_warm', dev):
            z, _ = ens.logits(b)
            logits.append(z.cpu())
            tw = to_warm(b['targets'], pos)
            if (tw >= 0).any():
                rows.append((metrics(z, tw), int(((tw >= 0).sum(1) > 0).sum())))
    report['test_users_metrics'] = avg(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, users=E['val_row'].to_numpy(), logits=torch.cat(logits).numpy(),
                        warm_ids=ens.warm_ids.cpu().numpy(), n_items=warm.shape[0], tau=tau, tau_first=tau_first,
                        **{k: v for k, v in cover.items()}, report=json.dumps(report, ensure_ascii=False))
    args.out.with_suffix('.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\ntest (тёплые ответы, только для отчёта): '
          + ', '.join(f'{k} {v:.4f}' for k, v in report['test_users_metrics'].items() if k in ('NDCG@20', 'Recall@50')))
    print(f'→ {args.out} (+ .json)')


def load_teacher_p(path: str | Path, M: int | None, dev, tau: float | None = None) -> tuple[np.ndarray, torch.Tensor]:
    """npz teacher_calibrate.py → (строки val, p (n_users, n_items)): softmax(логиты / τ) по тёплым, нули на новых;
    M — оставить M самых вероятных и перенормировать (None — весь тёплый каталог)."""
    z = np.load(path)
    t = float(z['tau']) if tau is None else tau
    p_w = (torch.as_tensor(z['logits'], device=dev) / t).softmax(1)
    if M is not None:
        thr = p_w.topk(M, 1).values[:, -1:]
        p_w = torch.where(p_w >= thr, p_w, torch.zeros_like(p_w))
        p_w = p_w / p_w.sum(1, keepdim=True)
    p = torch.zeros(p_w.shape[0], int(z['n_items']), device=dev)
    p[:, torch.as_tensor(z['warm_ids'], device=dev)] = p_w
    return z['users'], p


if __name__ == '__main__':
    main()
