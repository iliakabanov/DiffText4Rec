"""
Общая часть scripts/table_truth_own.py и scripts/table_truth_knn.py: при заданном «истинном» распределении следующего
товара p(· | h) — ожидаемый Recall@50 разных способов выдачи, в долях от V* (сумма 50 наибольших p_i).

Идеальные способы — в пространстве S_d (Qwen → нормировка → центрирование → первые d главных компонент → нормировка,
косинус), для каждого d из --dims:
  идеальный SASRec           — v_CE = argmax Σ p_i log softmax⟨v, e_i⟩ (норма свободна), его top-50;
  идеальная диффузия, 1 сэмпл — v = e_i, i ~ p, 50 ближайших (среднее по --ideal-samples сэмплам);
  сэмплер центров интересов   — интерес ~ его вес, v — центр интереса, 50 ближайших (ожидание точно);
  идеальная диффузия, частоты — top-50 самого p = V* (100 %).
Обученные модели — каждая в своём пространстве, в столбце своей размерности (--sasrec / --cosmos D=конфиг[:чекпойнт]);
для размерностей без чекпойнта — прочерк:
  SASRec                       — top-50 по model.retrieval_metric;
  COSMOS, 1 сэмпл (метрика)    — 50 ближайших к непрерывному сэмплу по dot / cosine / l2 (среднее по --samples);
  COSMOS, 10 сэмплов × 5       — первые 10 сэмплов по 5 ближайших, без повторов (как eval COSMOS);
  COSMOS, частоты M            — 50 книг с наибольшим счётчиком из M сэмплов, округление до ближайшей книги по l2.
Всё в fp32.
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
from frequencies import round_samples                                          # noqa: E402
from models.dreamrec import retrieve                                           # noqa: E402
from train import EVAL_SEED, seeded                                            # noqa: E402
from val_between_purity import fit_ce                                          # noqa: E402

F = torch.nn.functional
K_TOP = 50
METRICS = ('dot', 'cosine', 'l2')
IDEAL = ('идеальный SASRec (вектор CE)', 'идеальная диффузия, 1 сэмпл', 'сэмплер центров интересов',
         'идеальная диффузия, частоты')


def common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument('--dims', type=int, nargs='+', default=[1024, 64, 16], help='размерности идеальных способов')
    ap.add_argument('--sasrec', nargs='*', default=['1024=configs/books_temporal/sasrec_text_std_cosine.yaml:latest.pt'],
                    help='D=конфиг[:чекпойнт] обученного SASRec размерности D; пусто — без SASRec')
    ap.add_argument('--cosmos', nargs='*', default=['1024=configs/books_temporal/cosmos_text_z_mse.yaml:best.pt'],
                    help='D=конфиг[:чекпойнт] обученного COSMOS размерности D; пусто — без COSMOS')
    ap.add_argument('--users', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--samples', type=int, default=20, help='непрерывных сэмплов COSMOS на пользователя для выдачи по одному')
    ap.add_argument('--freq-M', type=int, default=10_000, help='сэмплов COSMOS для выдачи по частотам; 0 — без неё')
    ap.add_argument('--samples-per-call', type=int, default=500)
    ap.add_argument('--num-steps', type=int, help='шагов DDPM; по умолчанию eval.num_sample_steps конфига')
    ap.add_argument('--ideal-samples', type=int, default=20)
    ap.add_argument('--steps', type=int, default=300, help='шагов Adam для v_CE')
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--bs', type=int, default=32)


def parse_models(specs: list[str]) -> dict[int, tuple[str, str]]:
    out = {}
    for s in specs or []:
        d, rest = s.split('=', 1)
        cfg, _, ck = rest.partition(':')
        out[int(d)] = (cfg, ck or 'best.pt')
    return out


def load_model(config: str, checkpoint: str, dev):
    spec, cfg = load_model_config((ROOT / config).resolve())
    model = spec.build(cfg).to(dev)
    if checkpoint != 'random':                                          # random — только проверка кода
        ck = torch.load(Path(cfg.output.dir) / cfg.output.run_name / checkpoint, map_location=dev)
        model.load_state_dict(ck['model_state'])
        epoch = ck.get('epoch', '?')
    else:
        epoch = 'случайная инициализация'
    model.eval()
    return model, cfg, epoch


class Setup:
    """Данные, эмбеддинги, пространства S_d и обученные модели."""

    def __init__(self, args, users: np.ndarray, items: np.ndarray | None = None):
        """items — номера товаров каталога, которые остаются (например, тёплые); тогда пространства S_d (и PCA)
        строятся только по ним, и номера товаров везде — позиции в items. self.T при этом не перенумеровывается."""
        sys.stdout.reconfigure(encoding='utf-8')
        os.chdir(ROOT)
        torch.backends.cuda.matmul.allow_tf32 = False                   # честный fp32
        torch.backends.cudnn.allow_tf32 = False
        self.args = args
        self.dev = dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.users = users
        val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df')
        self.seqs = list(val['seq'])
        self.T = [np.asarray(t) for t in val['targets']]
        E = torch.tensor(np.asarray(pickle.load(open(ROOT / 'data/processed/books/qwen3-embedding-0.6b_text.pickle', 'rb'))),
                         dtype=torch.float32, device=dev)
        if items is not None:
            E = E[torch.as_tensor(items, device=dev)]
        self.N = E.shape[0]
        self.Xfull = F.normalize(E - E.mean(0), dim=1)
        X0 = F.normalize(E, dim=1)
        X0 = X0 - X0.mean(0)
        _, _, Vh = torch.linalg.svd(X0, full_matrices=False)
        self.X = {d: F.normalize(X0 @ Vh[:d].T, dim=1) for d in args.dims}
        self.sasrec = {d: load_model(c, k, dev) for d, (c, k) in parse_models(args.sasrec).items()}
        self.cosmos = {d: load_model(c, k, dev) for d, (c, k) in parse_models(args.cosmos).items()}
        for name, models in (('SASRec', self.sasrec), ('COSMOS', self.cosmos)):
            for d, (_, cfg, ep) in models.items():
                print(f'{name} d={d}: {cfg.output.run_name} (эпоха {ep})', flush=True)
        any_cfg = next(iter({**self.sasrec, **self.cosmos}.values()), (None, None, None))[1]
        if any_cfg is not None:
            ds = build_dataloaders(any_cfg.data.data_dir, batch_size=1, num_workers=0, seq_len=any_cfg.data.max_seq_len,
                                   padding_idx=any_cfg.data.padding_idx, splits=('val',), pin_memory=False)['val'].dataset
            self.loader = DataLoader(Subset(ds, users.tolist()), batch_size=args.bs, shuffle=False)
        else:
            self.loader = None

    def neighbours(self, items: np.ndarray, r: int) -> tuple[torch.Tensor, dict]:
        """r ближайших книг (полное пространство) к каждой из items → (таблица, позиция книги в ней)."""
        nt = torch.as_tensor(items, device=self.dev)
        nbr = torch.cat([(self.Xfull[nt[s:s + 1024]] @ self.Xfull.T).topk(r, 1).indices for s in range(0, len(items), 1024)])
        return nbr, {int(x): i for i, x in enumerate(items)}

    @torch.no_grad()
    def model_tops(self, batch, allowed: torch.Tensor | None = None) -> dict[tuple[str, int], torch.Tensor]:
        """Выдачи обученных моделей: (способ, d) → (B, L) или (S, B, L) по сэмплам; плюс частоты.
        allowed — номера товаров каталога, среди которых выдача (например, тёплые); номера в ответе — каталога."""
        a, dev = self.args, self.dev
        history, mask = batch['history'].to(dev), batch['mask'].to(dev)
        B = history.shape[0]
        sub = (lambda t: t) if allowed is None else (lambda t: t[allowed])          # таблица товаров → подмножество
        back = (lambda i: i) if allowed is None else (lambda i: allowed[i])          # номера подмножества → каталога
        tops = {}
        for d, (m, cfg, _) in self.sasrec.items():
            tops[('SASRec', d)] = back(retrieve(m(history, mask), sub(m._item_table()), cfg.model.retrieval_metric, K_TOP))
        for d, (m, cfg, _) in self.cosmos.items():
            steps = a.num_steps or cfg.eval.num_sample_steps
            items = sub(m.items.table)
            x = m.sample_many(history, mask, a.samples, steps).float()                       # (S, B, d)
            flat = x.reshape(a.samples * B, -1)
            for met in METRICS:
                t = back(retrieve(flat, items, met, K_TOP)).view(a.samples, B, K_TOP)
                tops[(f'COSMOS, 1 сэмпл ({met})', d)] = t
                tops[(f'COSMOS, 10 сэмплов × 5 ({met})', d)] = t[:min(10, a.samples), :, :5].permute(1, 0, 2).reshape(B, -1)
            if a.freq_M:
                counts = torch.zeros(B, items.shape[0], dtype=torch.int32, device=dev)
                done = 0
                while done < a.freq_M:
                    n = min(a.samples_per_call, a.freq_M - done)
                    s = m.sample_many(history, mask, n, steps).float()
                    near = round_samples(s, items, 'l2')                                     # (n, B)
                    counts.scatter_add_(1, near.T, torch.ones_like(near.T, dtype=torch.int32))
                    done += n
                tops[(f'COSMOS, частоты M = {a.freq_M:,} (l2)', d)] = back(counts.float().topk(K_TOP, 1).indices)
        return tops

    def ideal(self, W: torch.Tensor, X: torch.Tensor, wt: torch.Tensor, cen: torch.Tensor) -> dict[str, torch.Tensor]:
        """Идеальные способы в пространстве X при распределении W (B, N) и интересах: веса wt (B, m), центры cen (B, m, d)."""
        a = self.args
        R = lambda top: W.gather(1, top).sum(1)
        v = fit_ce(X, W, F.normalize(W @ X, dim=1), None, a.steps, a.lr)
        out = {IDEAL[0]: R((v @ X.T).topk(K_TOP, 1).indices)}
        smp = torch.multinomial(W, a.ideal_samples, replacement=True)
        out[IDEAL[1]] = torch.stack([R((X[smp[:, j]] @ X.T).topk(K_TOP, 1).indices) for j in range(a.ideal_samples)]).mean(0)
        rc = torch.zeros(W.shape[0], device=W.device)
        for b in range(W.shape[0]):
            ids = wt[b].nonzero().squeeze(1)
            tc = (cen[b, ids] @ X.T).topk(K_TOP, 1).indices                                 # (m, 50)
            rc[b] = (W[b][tc].sum(1) * wt[b, ids]).sum()
        out[IDEAL[2]] = rc
        out[IDEAL[3]] = W.topk(K_TOP, 1).values.sum(1)
        return out


def trained_R(W: torch.Tensor, tops: dict) -> dict[tuple[str, int], torch.Tensor]:
    out = {}
    for key, t in tops.items():
        if t.dim() == 3:                                                                     # по сэмплам → среднее
            out[key] = torch.stack([W.gather(1, t[j]).sum(1) for j in range(t.shape[0])]).mean(0)
        else:
            sel = torch.zeros_like(W, dtype=torch.bool).scatter_(1, t, True)                 # без повторов
            out[key] = (W * sel).sum(1)
    return out


def report(rows: list[dict], params: list[str], dims: list[int], out: Path, title: str) -> None:
    """rows: {параметры, 'способ', 'd', 'польз.', 'R', 'V*'} → таблицы «способ × d» (% от V*) по каждому набору параметров."""
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    df['% V*'] = df['R'] / df['V*'] * 100
    order = list(IDEAL) + [m for m in dict.fromkeys(df['способ']) if m not in IDEAL]
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    print(f'\n{title}\nОжидаемый Recall@50 по истинному распределению, % от V*; «—» — нет чекпойнта этой размерности')
    for key, x in df.groupby(params, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        tab = x.groupby(['способ', 'd'])['% V*'].mean().unstack('d').reindex(index=order, columns=dims)
        head = ', '.join(f'{p} = {v}' for p, v in zip(params, key))
        print(f'\n=== {head}; V* = {x["V*"].mean() * 100:.1f} %, пользователей {x["польз."].nunique()}')
        print(tab.map(lambda v: '—' if pd.isna(v) else f'{v:.1f}').to_string())
    print(f'\n→ {out}')
