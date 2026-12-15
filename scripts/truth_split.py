"""
Единый сплит пользователей для опытов с «истинным» распределением следующего товара p(· | h)
(«свои», «соседи», учитель — scripts/truths.py) и для учителя (SASRec с ID, scripts/teacher_configs.py).

Все пользователи val books_temporal (история до отсечки, ответы F — первые ≤ 5 книг после) делятся случайно:
  val-select (--select-share) — выбор конфигурации и эпохи учителя;
  val-calib  (--calib-share)  — температура τ учителя, калибровка, M₅₀ / M₈₀ / M₉₅;
  test       (остальные)      — все итоговые таблицы; хранится в фиксированном случайном порядке, опыты берут первых N
                                (подвыборки вложены: первые 1000 ⊂ первые 5000 ⊂ …).
Тёплые товары — встречавшиеся в train (data.new_item_mask). Учителю на val нужны только тёплые ответы: в val_data.df
(val-select) и calib_data.df (val-calib) — пользователи, у которых они есть, и только они; next = первый из них.

Выход data/processed/books_truth/:
  train_data.df, data_statis.df — копии books_temporal (данные обучения учителя);
  val_data.df, calib_data.df    — val-select и val-calib с тёплыми ответами (колонка val_row — строка val books_temporal);
  test_rows.npy                  — строки val books_temporal пользователей test в фиксированном порядке;
  val_select_rows.npy, val_calib_rows.npy — все строки частей (и без тёплых ответов);
  warm_items.npy                 — (n_items,) bool; split.json — сид, доли, размеры.

    python scripts/truth_split.py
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

OUT = ROOT / 'data/processed/books_truth'


def warm_part(val: pd.DataFrame, rows: np.ndarray, warm: np.ndarray) -> pd.DataFrame:
    """Строки rows с тёплыми ответами: только тёплые ответы, пользователи без них выкидываются."""
    part = val.iloc[rows].copy()
    part['val_row'] = rows
    part['targets'] = [[t for t in ts if warm[t]] for ts in part['targets']]
    part = part[part['targets'].map(len) > 0].copy()
    part['next'] = part['targets'].map(lambda ts: ts[0])
    return part.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', type=Path, default=ROOT / 'data/processed/books_temporal')
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--select-share', type=float, default=0.25)
    ap.add_argument('--calib-share', type=float, default=0.25)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    val = pd.read_pickle(args.src / 'val_data.df')
    n_items = int(pd.read_pickle(args.src / 'data_statis.df')['item_num'].iloc[0])
    warm = ~new_item_mask(args.src, n_items).numpy()

    perm = np.random.default_rng(args.seed).permutation(len(val))
    n_sel, n_cal = round(args.select_share * len(val)), round(args.calib_share * len(val))
    sel, cal, test = np.sort(perm[:n_sel]), np.sort(perm[n_sel:n_sel + n_cal]), perm[n_sel + n_cal:]   # test — в порядке

    A, B = warm_part(val, sel, warm), warm_part(val, cal, warm)
    args.out.mkdir(parents=True, exist_ok=True)
    for f in ('train_data.df', 'data_statis.df'):
        shutil.copy2(args.src / f, args.out / f)
    A.to_pickle(args.out / 'val_data.df')
    B.to_pickle(args.out / 'calib_data.df')
    np.save(args.out / 'test_rows.npy', test)
    np.save(args.out / 'val_select_rows.npy', sel)
    np.save(args.out / 'val_calib_rows.npy', cal)
    np.save(args.out / 'warm_items.npy', warm)

    has_warm = np.array([any(warm[t] for t in ts) for ts in val['targets']])
    info = {'src': str(args.src.relative_to(ROOT)), 'seed': args.seed, 'select_share': args.select_share,
            'calib_share': args.calib_share, 'n_val_users': len(val), 'n_items': n_items, 'warm_items': int(warm.sum()),
            'val_select': len(sel), 'val_select_with_warm_answers': len(A),
            'val_calib': len(cal), 'val_calib_with_warm_answers': len(B),
            'test': len(test), 'test_with_warm_answers': int(has_warm[test].sum())}
    (args.out / 'split.json').write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    assert len(set(sel) | set(cal) | set(test)) == len(val)

    ans = lambda rows, col='targets', df=val: np.mean([len(t) for t in df.iloc[rows][col]])
    print(f'Пользователей val {len(val):,}; тёплых товаров {warm.sum():,} из {n_items:,}')
    print(f'val-select {len(sel):,} (с тёплыми ответами {len(A):,}, тёплых ответов в среднем {np.mean(A["targets"].map(len)):.2f})')
    print(f'val-calib  {len(cal):,} (с тёплыми ответами {len(B):,}, тёплых ответов в среднем {np.mean(B["targets"].map(len)):.2f})')
    print(f'test       {len(test):,} (ответов в среднем {ans(test):.2f}; с тёплыми ответами {has_warm[test].sum():,}); '
          f'первые 5000 — ответов в среднем {ans(test[:5000]):.2f}')
    print(f'→ {args.out}')


if __name__ == '__main__':
    main()
