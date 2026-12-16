"""
Кросс-фиттинг учителя (SASRec с ID) для дистилляции в текстовый SASRec: учитель части f обучается на пользователях
остальных частей и даёт мягкие цели p_T только пользователям части f — их последовательностей он не видел.

Все пользователи обучающих данных (books_truth/train_data.df: всё до отсечки) случайно делятся на --folds частей по
user_id. Для части f — data/processed/books_truth_fold<f>/:
  train_data.df  — строки пользователей НЕ из части f (обучение учителя f);
  val_data.df    — пользователи val-select из части f с тёплыми ответами (выбор эпохи учителя f);
  calib_data.df  — пользователи val-calib из части f с тёплыми ответами (τ учителя f);
  data_statis.df — копия; warm_items.npy — товары, которые видел учитель f (его train).
Общий файл data/processed/books_truth/user_folds.parquet — user_id → часть.

    python scripts/truth_split.py && python scripts/teacher_folds.py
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

SPLIT = ROOT / 'data/processed/books_truth'


def fold_dir(f: int) -> Path:
    return ROOT / f'data/processed/books_truth_fold{f}'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    train = pd.read_pickle(SPLIT / 'train_data.df')
    sel, cal = pd.read_pickle(SPLIT / 'val_data.df'), pd.read_pickle(SPLIT / 'calib_data.df')
    n_items = int(pd.read_pickle(SPLIT / 'data_statis.df')['item_num'].iloc[0])
    uids = np.sort(train['user_id'].astype(str).unique())
    fold = pd.Series(np.random.default_rng(args.seed).permutation(len(uids)) % args.folds, index=uids, name='fold')
    fold.rename_axis('user_id').reset_index().to_parquet(SPLIT / 'user_folds.parquet', index=False)

    info = {'folds': args.folds, 'seed': args.seed, 'users': len(uids), 'parts': []}
    for f in range(args.folds):
        out = fold_dir(f)
        out.mkdir(parents=True, exist_ok=True)
        in_f = lambda df: df['user_id'].astype(str).map(fold).eq(f)
        tr = train[~in_f(train)].reset_index(drop=True)
        tr.to_pickle(out / 'train_data.df')
        shutil.copy2(SPLIT / 'data_statis.df', out / 'data_statis.df')
        warm = ~new_item_mask(out, n_items).numpy()
        np.save(out / 'warm_items.npy', warm)
        warm_all = np.load(SPLIT / 'warm_items.npy')
        keep = lambda df: df.assign(targets=[[t for t in ts if warm[t]] for ts in df['targets']]) \
            .loc[lambda x: x['targets'].map(len) > 0].assign(next=lambda x: x['targets'].map(lambda t: t[0]))
        v, c = keep(sel[in_f(sel)]).reset_index(drop=True), keep(cal[in_f(cal)]).reset_index(drop=True)
        v.to_pickle(out / 'val_data.df')
        c.to_pickle(out / 'calib_data.df')
        part = {'fold': f, 'teacher_train_users': len(tr), 'fold_users': int((fold == f).sum()),
                'val_select': len(v), 'val_calib': len(c), 'warm_items': int(warm.sum()),
                'warm_items_all': int(warm_all.sum())}
        info['parts'].append(part)
        print(f'часть {f}: учитель учится на {len(tr):,} польз., цели для {part["fold_users"]:,}; val-select {len(v):,}, '
              f'val-calib {len(c):,}; товаров видел {part["warm_items"]:,} из {part["warm_items_all"]:,} тёплых', flush=True)
    (SPLIT / 'user_folds.json').write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'→ {SPLIT / "user_folds.parquet"}, data/processed/books_truth_fold0..{args.folds - 1}')


if __name__ == '__main__':
    main()
