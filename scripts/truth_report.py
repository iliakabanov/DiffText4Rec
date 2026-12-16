"""
Сводные таблицы опытов с «истинным» распределением p(· | h) (scripts/truths.py): идеальные способы и R_max
(scripts/val_best_vector.py) + обученные модели (scripts/table_truth.py) на одних и тех же первых N пользователях test.

  таблицы 1–3 — по истине: блок на каждое значение параметра, строки — способы, столбцы — d;
  таблица 4   — сводная: по одному параметру каждой истины (--pick), d = 1024 и --small-d.
Всё — ожидаемый Recall@50 по истинному p, % от V* (среднее по пользователям отношения R / V*); «—» — нет модели этой
размерности; * — частоты COSMOS только на пользователях их оценки распределения.

    python scripts/truth_report.py --users 5000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / 'checkpoints/books_truth'
PARAMS = {'own': ['r'], 'knn': ['k', 'r'], 'teacher': ['M']}
NAMES = {'own': '«Свои ответы», полный каталог', 'knn': '«Соседи», полный каталог', 'teacher': 'Учитель, тёплый каталог'}
IDEAL = {'R(v_CE)': 'идеальный SASRec (v_CE)', 'R_max': 'лучший вектор (R_max)',
         'E R(сэмпл)': 'идеальная диффузия, точный сэмпл', 'E R(центры)': 'сэмплер центров интересов'}
TRAINED = {'SASRec': 'обученный SASRec', 'COSMOS, 1 сэмпл (l2)': 'COSMOS, 1 сэмпл',
           'COSMOS, 10 сэмплов × 5 (l2)': 'COSMOS, 10 сэмплов × 5'}
DIMS = [1024, 256, 64, 16]


def load(truth: str, n: int) -> pd.DataFrame | None:
    """Длинная таблица: параметры, d, способ, польз., % V*."""
    params, parts = PARAMS[truth], []
    f = DIR / f'best_vector_{truth}_test{n}.csv'
    if f.exists():
        x = pd.read_csv(f)
        x['R_max'] = x[['R_max', 'R лучшего кандидата']].max(axis=1)          # ничьи на 50-м месте (старые прогоны)
        for c, name in IDEAL.items():
            parts.append(pd.DataFrame({**{p: x[p] for p in params}, 'd': x['d'], 'способ': name, 'польз.': x['польз.'],
                                       '%': x[c] / x['V*'] * 100, 'V*': x['V*']}))
        parts.append(pd.DataFrame({**{p: x[p] for p in params}, 'd': x['d'], 'способ': 'сэмпл лучше v_CE, % польз.',
                                   'польз.': x['польз.'], '%': (x['E R(сэмпл)'] > x['R(v_CE)'] + 1e-3 * x['V*']) * 100.0,
                                   'V*': x['V*']}))
    f = DIR / f'trained_{truth}_test{n}.csv'
    if f.exists():
        x = pd.read_csv(f)
        x['способ'] = x['способ'].map(lambda m: TRAINED.get(m, 'COSMOS, частоты *' if m.startswith('COSMOS, частоты') else None))
        x = x.dropna(subset=['способ'])
        parts.append(pd.DataFrame({**{p: x[p] for p in params}, 'd': x['d'], 'способ': x['способ'], 'польз.': x['польз.'],
                                   '%': x['R'] / x['V*'] * 100, 'V*': x['V*']}))
    return pd.concat(parts, ignore_index=True) if parts else None


def key_str(params: list[str], key) -> str:
    key = key if isinstance(key, tuple) else (key,)
    return ', '.join(f'{p} = {v}' for p, v in zip(params, key))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--users', type=int, default=5000, help='N в именах файлов: первые N test')
    ap.add_argument('--small-d', type=int, default=64)
    ap.add_argument('--pick', nargs=3, default=['25', '50,5', 'весь'], help='параметр для таблицы 4: own, knn, teacher')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    pd.set_option('display.width', 250)
    order = list(IDEAL.values()) + ['сэмпл лучше v_CE, % польз.'] + list(TRAINED.values()) + ['COSMOS, частоты *']

    data = {t: load(t, args.users) for t in PARAMS}
    for i, (truth, df) in enumerate(data.items(), 1):
        if df is None:
            print(f'\n=== Таблица {i}. {NAMES[truth]}: нет файлов в {DIR}')
            continue
        params = PARAMS[truth]
        print(f'\n=== Таблица {i}. {NAMES[truth]}; пользователей {df["польз."].nunique():,}')
        for key, x in df.groupby(params, sort=False):
            vstar = x.drop_duplicates('польз.')['V*'].mean() * 100
            tab = x.groupby(['способ', 'd'])['%'].mean().unstack('d').reindex(index=order, columns=DIMS).dropna(how='all')
            print(f'\n{key_str(params, key)} (V* = {vstar:.1f} %)')
            print(tab.map(lambda v: '—' if pd.isna(v) else f'{v:.1f}').to_string())

    cols = {'идеальный SASRec (v_CE)': 'SASRec идеальный', 'идеальная диффузия, точный сэмпл': 'диффузия идеальная',
            'обученный SASRec': 'SASRec обученный', 'COSMOS, 1 сэмпл': 'COSMOS 1 сэмпл', 'COSMOS, частоты *': 'COSMOS частоты *'}
    rows = []
    for truth, pick in zip(PARAMS, args.pick):
        df = data[truth]
        if df is None:
            continue
        vals = pick.split(',')
        sel = pd.Series(True, index=df.index)
        for p, v in zip(PARAMS[truth], vals):
            sel &= df[p].astype(str) == v
        for d in (1024, args.small_d):
            x = df[sel & (df['d'] == d)]
            row = {'истина': f'{NAMES[truth]} ({key_str(PARAMS[truth], tuple(vals))})', 'd': d}
            row.update({short: x.loc[x['способ'] == m, '%'].mean() for m, short in cols.items()})
            rows.append(row)
    print('\n=== Таблица 4. Сводная: % от V*')
    t4 = pd.DataFrame(rows).set_index(['истина', 'd'])
    print(t4.map(lambda v: '—' if pd.isna(v) else f'{v:.1f}').to_string())


if __name__ == '__main__':
    main()
