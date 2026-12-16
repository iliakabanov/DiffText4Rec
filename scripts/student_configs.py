"""
Ученик — текстовый SASRec (S_1024: Qwen, центрирование, нормировка строк; скор ⟨h, e⟩ со свободной нормой h и
обучаемым множителем) на целях A / C / D / E (src/models/distill.py), учителя — части кросс-фиттинга
(scripts/teacher_folds.py, teacher_calibrate.py --data books_truth_fold<f> --users 0).

Данные: data/processed/books_truth_student — train как books_truth (всё до отсечки), val = val-select со ВСЕМИ ответами
(и новыми книгами: модель текстовая); выбор эпохи — NDCG@20 на нём, выдача по всему каталогу.

Режимы:
  --search                      — поиск архитектуры на A: n_layers × dropout × lr (8 конфигураций, один сид);
  --loss <лучший A run_name>    — по 2 настройки лосса на C, D, E с той же архитектурой (одинаковый бюджет):
                                  C: lr × {1, 1/3}; D: top_m {50, 200}; E: e_tau1 {0.1, 0.3} (в std косинусов), якорь D (e_lambda 10), lr 1e-4,
                                  со стартом с готовой модели (--init; брали лучшую D);
  --seeds-for <run_name>        — та же конфигурация с сидами --seeds.

    python scripts/student_configs.py --search
    python scripts/student_configs.py --loss student_A_b1_do0.1_lr0.0001_s42 --init checkpoints/books_truth/<лучший C>/best.pt
    python scripts/student_configs.py --seeds-for <run_name> --seeds 43 44
"""
from __future__ import annotations

import argparse
import itertools
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'configs/books_truth'
DATA = ROOT / 'data/processed/books_truth_student'
FOLDS = 5

TEMPLATE = """\
seed: {seed}
model_type: sasrec_distill   # ученик: текстовый SASRec на целях учителя (scripts/student_configs.py)

data:
  data_dir: ./data/processed/books_truth_student   # train — всё до отсечки; val — val-select со всеми ответами
  padding_idx: 55926
  n_items: 55926
  batch_size: 256
  num_workers: 4
  max_seq_len: 49

model:
  items:
    source: text
    emb_path: ./data/processed/books/qwen3-embedding-0.6b_text.pickle
    preprocess:              # S_1024: центрирование + нормировка строк (как в опытах с истинами)
      center: true
      pca: null
      scale_std: none
      l2_normalize: true
  n_heads: 2
  n_layers: {n_layers}
  d_ff: 1024
  dropout: {dropout}
  loss: ce
  neg_ratio: 64
  temperature: 1             # начальный множитель скора 1 (‖h‖ ≈ √1024 после LayerNorm → логиты до ±32); обучается
  loss_metric: dot           # ⟨h, e⟩, h без нормировки — норма под пользователя
  retrieval_metric: dot
  train_prefixes: true
  target_window: 1
  train_items_only: true     # softmax лосса — по тёплым; выдача — по всему каталогу
  variant: {variant}
  teachers: [{teachers}]
  teacher_ckpt: best.pt
  teacher_calib: ./checkpoints/books_truth/teacher_fold{{fold}}_p.json
  user_folds: ./data/processed/books_truth/user_folds.parquet
  top_m: {top_m}
  k_recall: 50
  e_tau0: {e_tau0}            # E: τ порога в стандартных отклонениях косинусов, в начале
  e_tau1: {e_tau1}
  e_steps: {e_steps}
  e_lambda: {e_lambda}          # E: лосс = лосс D + e_lambda · гладкий Recall (якорь)
  init_checkpoint: {init}

optimizer:
  name: adam
  lr: {lr}
  weight_decay: 0
  grad_clip: 1.0
  num_epochs: {epochs}
  warmup_epochs: 1
  ema_decay: null

eval:
  every_epochs: 1
  top_k: [20, 50]
  select_metric: NDCG@20
  exclude_seen: false

output:
  dir: ./checkpoints/books_truth
  run_name: {run_name}
"""
TEACHERS = ', '.join(f'./configs/books_truth/teacher_fold{f}_d256_b2_do0.3_s42.yaml' for f in range(FOLDS))
DEFAULTS = dict(top_m=50, e_tau0=1.0, e_tau1=0.1, e_steps=5_000, e_lambda=10.0, init='null', epochs=20)   # E: τ доходит до e_tau1 за ~17 эпох


def make_data() -> None:
    """books_truth_student: train и статистика как books_truth, val — val-select со всеми ответами."""
    if (DATA / 'val_data.df').exists():
        return
    src = ROOT / 'data/processed/books_truth'
    DATA.mkdir(parents=True, exist_ok=True)
    for f in ('train_data.df', 'data_statis.df'):
        shutil.copy2(src / f, DATA / f)
    import numpy as np
    sel = np.load(src / 'val_select_rows.npy')
    val = pd.read_pickle(ROOT / 'data/processed/books_temporal/val_data.df').iloc[sel].copy()
    val['val_row'] = sel
    val.reset_index(drop=True).to_pickle(DATA / 'val_data.df')
    print(f'{DATA}: val-select {len(val):,} пользователей со всеми ответами')


def name(p: dict) -> str:
    extra = {'C': f'_lr{p["lr"]:g}', 'D': f'_m{p["top_m"]}', 'E': f'_t{p["e_tau1"]:g}_l{p["e_lambda"]:g}'}.get(p['variant'], '')
    return f'student_{p["variant"]}_b{p["n_layers"]}_do{p["dropout"]}_lr{p["base_lr"]:g}{extra}_s{p["seed"]}' \
        if p['variant'] != 'A' else f'student_A_b{p["n_layers"]}_do{p["dropout"]}_lr{p["lr"]:g}_s{p["seed"]}'


E_LR = 1e-4   # E дообучается с готовой D: гладкая цель даёт редкий шумный градиент, полный шаг Adam при 3e-4 — по шуму


def write(p: dict) -> str:
    p = {**DEFAULTS, 'base_lr': p.get('lr'), **p}
    if p['variant'] == 'E':
        p['lr'] = E_LR
    run = name(p)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{run}.yaml').write_text(TEMPLATE.format(**p, teachers=TEACHERS, run_name=run), encoding='utf-8')
    return run


def parse(run: str) -> dict:
    m = re.match(r'student_(\w)_b(\d+)_do([\d.]+)_lr([\d.e-]+)(?:_(lr|m|t)([\d.e-]+))?(?:_l([\d.]+))?_s(\d+)$', run)
    if not m:
        raise ValueError(f'не разобрать имя {run}')
    v, b, do, lr, k, val, lam, s = m.groups()
    p = {'variant': v, 'n_layers': int(b), 'dropout': float(do), 'lr': float(lr), 'base_lr': float(lr), 'seed': int(s)}
    if k == 'lr':
        p['lr'] = float(val)
    elif k == 'm':
        p['top_m'] = int(val)
    elif k == 't':
        p['e_tau1'] = float(val)
    if lam:
        p['e_lambda'] = float(lam)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--search', action='store_true')
    ap.add_argument('--loss', help='лучший run_name поиска на A')
    ap.add_argument('--init', help='E: чекпойнт модели C, с которого стартует обучение')
    ap.add_argument('--seeds-for')
    ap.add_argument('--seeds', type=int, nargs='+', default=[43, 44])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=20, help='у A плато NDCG@20 с ~17-й эпохи при lr 1e-4')
    args = ap.parse_args()
    make_data()
    DEFAULTS['epochs'] = args.epochs

    if args.search:
        grid = itertools.product((1, 2), (0.1, 0.3), (1e-4, 3e-4))
        runs = [write({'variant': 'A', 'n_layers': b, 'dropout': do, 'lr': lr, 'seed': args.seed}) for b, do, lr in grid]
    elif args.loss:
        a = parse(args.loss)
        arch = {k: a[k] for k in ('n_layers', 'dropout', 'lr')}
        runs = [write({**arch, 'variant': 'C', 'lr': a['lr'] * f, 'base_lr': a['lr'], 'seed': args.seed}) for f in (1, 1 / 3)]
        runs += [write({**arch, 'variant': 'D', 'top_m': m, 'seed': args.seed}) for m in (50, 200)]
        if args.init:
            runs += [write({**arch, 'variant': 'E', 'e_tau1': t, 'init': args.init, 'seed': args.seed})
                     for t in (0.1, 0.3)]
        else:
            print('E не создан: нужен --init с чекпойнтом лучшей модели C')
    else:
        p = parse(args.seeds_for)
        src = (OUT / f'{args.seeds_for}.yaml').read_text(encoding='utf-8')
        init = re.search(r'init_checkpoint: (.+)', src).group(1).strip()
        runs = [write({**p, 'seed': s, 'init': init}) for s in args.seeds]

    for r in runs:
        print(f'  {r}')
    print('\nЗапуск одной строкой:')
    print(' && '.join(f'python src/train.py --config configs/books_truth/{r}.yaml' for r in runs))


if __name__ == '__main__':
    main()
