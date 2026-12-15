"""
Разбиение для учителя (SASRec с ID, третья «истина» p_T в опыте с идеальными моделями).

Пользователи val (books_temporal) — три непересекающиеся части:
  оценочные — 1000 строк val, что и в scripts/val_best_vector.py (np.random.default_rng(0).choice, sort):
              только расчёт p_T и итоговых таблиц;
  A         — случайная половина остальных: выбор конфигурации и эпохи учителя (val при обучении);
  B         — вторая половина: подбор τ, калибровка, кривая покрытия для M.
Обучающие данные — books_temporal/train_data.df без изменений: все взаимодействия до отсечки у всех пользователей.
Тёплые товары — встречавшиеся в train (data.new_item_mask, как train_items_only). В A и B ответы — только тёплые,
пользователи без тёплых ответов исключены; next = первый тёплый ответ (нужен только формату).

Выход data/processed/books_teacher/:
  train_data.df, data_statis.df — копии books_temporal;
  val_data.df   — A (читается train.py как val);
  calib_data.df — B;
  eval_data.df  — оценочные, все ответы (targets) и тёплые (targets_warm); у части тёплых ответов нет — p_T от
                  ответов не зависит;
  warm_items.npy — (n_items,) bool; split.json — сиды и размеры.
У всех частей колонка val_row — номер строки в books_temporal/val_data.df.

    python scripts/teacher_split.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from data import new_item_mask   # noqa: E402


def warm_part(val: pd.DataFrame, rows: np.ndarray, warm: np.ndarray) -> pd.DataFrame:
    """Строки rows с тёплыми ответами; пользователи без них выкидываются."""
    part = val.iloc[rows].copy()
    part['val_row'] = rows
    part['targets'] = [[t for t in ts if warm[t]] for ts in part['targets']]
    part = part[part['targets'].map(len) > 0].copy()
    part['next'] = part['targets'].map(lambda ts: ts[0])
    return part.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', type=Path, default=ROOT / 'data/processed/books_temporal')
    ap.add_argument('--out', type=Path, default=ROOT / 'data/processed/books_teacher')
    ap.add_argument('--eval-users', type=int, default=1000)
    ap.add_argument('--eval-seed', type=int, default=0, help='как --seed в val_best_vector.py')
    ap.add_argument('--ab-seed', type=int, default=1)
    args = ap.parse_args()

    val = pd.read_pickle(args.src / 'val_data.df')
    n_items = int(pd.read_pickle(args.src / 'data_statis.df')['item_num'].iloc[0])
    warm = ~new_item_mask(args.src, n_items).numpy()

    ev = np.sort(np.random.default_rng(args.eval_seed).choice(len(val), min(args.eval_users, len(val)), replace=False))
    rest = np.setdiff1d(np.arange(len(val)), ev)
    rest = np.random.default_rng(args.ab_seed).permutation(rest)
    a_rows, b_rows = np.sort(rest[:len(rest) // 2]), np.sort(rest[len(rest) // 2:])

    A, B = warm_part(val, a_rows, warm), warm_part(val, b_rows, warm)
    E = val.iloc[ev].copy()
    E['val_row'] = ev
    E['targets_warm'] = [[t for t in ts if warm[t]] for ts in E['targets']]
    E = E.reset_index(drop=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for f in ('train_data.df', 'data_statis.df'):
        shutil.copy2(args.src / f, args.out / f)
    A.to_pickle(args.out / 'val_data.df')
    B.to_pickle(args.out / 'calib_data.df')
    E.to_pickle(args.out / 'eval_data.df')
    np.save(args.out / 'warm_items.npy', warm)

    n_warm_e = int((E['targets_warm'].map(len) > 0).sum())
    info = {'src': str(args.src.relative_to(ROOT)), 'eval_seed': args.eval_seed, 'ab_seed': args.ab_seed,
            'n_items': n_items, 'warm_items': int(warm.sum()),
            'eval_users': len(E), 'eval_with_warm_answers': n_warm_e,
            'A_rows': len(a_rows), 'A_users': len(A), 'B_rows': len(b_rows), 'B_users': len(B)}
    (args.out / 'split.json').write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')

    assert not (set(A['val_row']) & set(B['val_row'])) and not (set(E['val_row']) & (set(A['val_row']) | set(B['val_row'])))
    share = lambda df, col: np.mean([len(t) for t in df[col]])
    print(f'Тёплых товаров {warm.sum():,} из {n_items:,}')
    print(f'Оценочные: {len(E):,} (с тёплыми ответами {n_warm_e:,}); ответов в среднем {share(E, "targets"):.2f}, '
          f'тёплых {share(E, "targets_warm"):.2f}')
    print(f'A: строк {len(a_rows):,} → с тёплыми ответами {len(A):,}, тёплых ответов в среднем {share(A, "targets"):.2f}')
    print(f'B: строк {len(b_rows):,} → с тёплыми ответами {len(B):,}, тёплых ответов в среднем {share(B, "targets"):.2f}')
    print(f'→ {args.out}')


if __name__ == '__main__':
    main()
