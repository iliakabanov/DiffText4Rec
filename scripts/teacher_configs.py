"""
Конфиги учителя (SASRec с обучаемыми ID на тёплом каталоге) для data/processed/books_truth (scripts/truth_split.py).

Поиск: --n случайных конфигураций из сетки размерность × число блоков × dropout, один сид (--seed);
сиды лучшей: --seeds-for <run_name> --seeds 43 44 — та же конфигурация с другими сидами.
Общее для всех: полная CE по тёплому каталогу (train_items_only), лосс на каждой позиции (train_prefixes),
выдача и оценка — тоже только среди тёплых (rank_train_items_only), Adam lr 1e-3, батч 256, фиксированное число эпох
без ранней остановки, оценка на val-select каждую эпоху, best.pt — по NDCG@20 (ранжирование dot). Длина истории — как в
пайплайне (49). FFN блока шириной d (как в исходном SASRec).

    python scripts/teacher_configs.py                       # 10 конфигураций поиска + команды запуска
    python scripts/teacher_configs.py --seeds-for teacher_d128_b2_do0.3_s42 --seeds 43 44
    python scripts/teacher_configs.py --seeds-for teacher_d256_b2_do0.3_s42 --folds 5 --epochs 20   # кросс-фиттинг
"""
from __future__ import annotations

import argparse
import itertools
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'configs/books_truth'

GRID = {'d_model': (64, 128, 256), 'n_layers': (2, 3), 'dropout': (0.1, 0.3, 0.5)}

TEMPLATE = """\
seed: {seed}
model_type: sasrec    # учитель: SASRec с обучаемыми ID на тёплом каталоге (scripts/teacher_configs.py)

data:
  data_dir: ./data/processed/{data_dir}   # scripts/truth_split.py / teacher_folds.py: val = val-select (тёплые ответы)
  padding_idx: 55926
  n_items: 55926
  batch_size: 256
  num_workers: 4
  max_seq_len: 49          # как в пайплайне: длина истории до отсечки ≤ 49

model:
  d_model: {d_model}
  n_heads: 2
  n_layers: {n_layers}
  d_ff: {d_model}
  dropout: {dropout}
  tie_weights: true
  loss: ce                 # полная CE
  neg_ratio: 64            # не используется при ce
  temperature: 1
  loss_metric: dot
  retrieval_metric: dot
  train_prefixes: true     # каждая позиция предсказывает следующий товар
  target_window: 1
  train_items_only: true   # softmax только по тёплым товарам
  rank_train_items_only: true   # выдача и оценка тоже только среди тёплых

optimizer:
  name: adam
  lr: 1e-3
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


def run_name(d_model: int, n_layers: int, dropout: float, seed: int) -> str:
    return f'teacher_d{d_model}_b{n_layers}_do{dropout}_s{seed}'


def write(params: dict, seed: int, epochs: int, fold: int | None = None) -> str:
    name = run_name(**params, seed=seed) if fold is None else run_name(**params, seed=seed).replace('teacher_', f'teacher_fold{fold}_')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.yaml').write_text(TEMPLATE.format(**params, seed=seed, epochs=epochs, run_name=name,
                                                              data_dir='books_truth' if fold is None else f'books_truth_fold{fold}'), encoding='utf-8')
    return name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=10, help='конфигураций поиска')
    ap.add_argument('--pick-seed', type=int, default=0, help='сид случайного выбора конфигураций')
    ap.add_argument('--seed', type=int, default=42, help='сид обучения в поиске')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--seeds-for', help='run_name лучшей конфигурации поиска')
    ap.add_argument('--seeds', type=int, nargs='+', default=[43, 44])
    ap.add_argument('--folds', type=int, default=0, help='учителя частей кросс-фиттинга (scripts/teacher_folds.py) для --seeds-for')
    args = ap.parse_args()

    if args.seeds_for and args.folds:
        p = args.seeds_for.removeprefix('teacher_').split('_')
        params = {'d_model': int(p[0][1:]), 'n_layers': int(p[1][1:]), 'dropout': float(p[2][2:])}
        names = [write(params, int(p[3][1:]), args.epochs, fold=f) for f in range(args.folds)]
    elif args.seeds_for:
        p = args.seeds_for.removeprefix('teacher_').split('_')
        params = {'d_model': int(p[0][1:]), 'n_layers': int(p[1][1:]), 'dropout': float(p[2][2:])}
        names = [write(params, s, args.epochs) for s in args.seeds]
    else:
        combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
        picked = random.Random(args.pick_seed).sample(combos, min(args.n, len(combos)))
        names = [write(c, args.seed, args.epochs) for c in picked]

    for n in names:
        print(f'  {n}')
    print('\nЗапуск одной строкой:')
    print(' && '.join(f'python src/train.py --config configs/books_truth/{n}.yaml' for n in names))


if __name__ == '__main__':
    main()
