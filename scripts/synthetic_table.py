"""
Сводная таблица по 8 синтетическим датасетам (between/random × gauss/center/itemw1.5/uniform), Recall@50.

Оракульные колонки (ожидаемый Recall@50 по w(h) генератора) — из сохранённых расчётов:
    scripts/synthetic_G.py           → V*, лучший линейный v (нижняя оценка; берётся max с CE-оптимумом), G;
    scripts/synthetic_ce_opt.py      → CE-оптимум, MSE-оптимум μ_w (dot) — по первым 2000 пользователям;
    scripts/synthetic_one_sample.py  → идеальный один сэмпл, частоты 1000 точных сэмплов.
Модели (latest.pt, фактический Recall@50 по 5 ответам val, все пользователи) — считаются здесь:
    SASRec CE (sasrec_text_*), диффузия COSMOS: один сэмпл (среднее по --seeds), частоты M=1000
    (per_user_M1000.npz из scripts/synthetic_freq.py).

    python scripts/synthetic_table.py --out checkpoints/synthetic_table.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from builders import load_model_config                       # noqa: E402
from data import build_dataloaders                            # noqa: E402
from frequencies import exclude_seen, tie_averaged_metrics    # noqa: E402

DATASETS = [(d, v) for v in ('gauss', 'center', 'itemw1.5', 'uniform') for d in ('between', 'random')]
ORACLE = {'gauss': ('synthetic_G', 'synthetic_ce_opt_2000', 'synthetic_one_sample_M1000'),
          'uniform': ('synthetic_G', 'synthetic_ce_opt_2000', 'synthetic_one_sample_M1000'),
          'center': ('synthetic_G_center', 'synthetic_ce_opt_center', 'synthetic_one_sample_center'),
          'itemw1.5': ('synthetic_G_itemw', 'synthetic_ce_opt_itemw', 'synthetic_one_sample_itemw')}
GROUPS = {'двухмод.': ('двухмод. все', 'двухмод.', 'bimodal'), 'одномод.': ('одномод.', 'одномод.', 'unimodal')}


def name(dist: str, var: str) -> str:
    return dist if var == 'gauss' else f'{dist}_{var}'


def load_model(config: str, dev):
    spec, cfg = load_model_config(ROOT / config)
    model = spec.build(cfg).to(dev)
    model.load_state_dict(torch.load(Path(cfg.output.dir) / cfg.output.run_name / 'latest.pt', map_location=dev)['model_state'])
    return model.eval(), cfg


@torch.no_grad()
def model_recalls(dist: str, var: str, seeds: int, dev) -> dict[str, np.ndarray]:
    sas, cfg = load_model(f'configs/synthetic/sasrec_text_{name(dist, var)}.yaml', dev)
    cos, ccfg = load_model(f'configs/synthetic/cosmos_{name(dist, var)}.yaml', dev)
    loader = build_dataloaders(cfg.data.data_dir, batch_size=2000, num_workers=0, seq_len=cfg.data.max_seq_len,
                               padding_idx=cfg.data.padding_idx, splits=('val',))['val']
    E = cos.items.table
    out = {'sasrec': [], 'one': []}
    for bi, b in enumerate(loader):
        h, m, t = (b[k].to(dev) for k in ('history', 'mask', 'targets'))
        rec = lambda s: tie_averaged_metrics(exclude_seen(s.float(), h), t, (50,))['Recall@50']
        out['sasrec'].append(rec(sas._ce_logits(sas(h, m))).cpu().numpy())
        ctx = cos.encode_history(h, m)
        one = []
        for s in range(seeds):
            torch.manual_seed(1000 * s + bi)
            one.append(rec(cos.sample(ctx, ccfg.eval.num_sample_steps) @ E.T).cpu().numpy())
        out['one'].append(np.mean(one, 0))
    r = {k: np.concatenate(v) for k, v in out.items()}
    f = np.load(Path(ccfg.output.dir) / ccfg.output.run_name / 'frequencies_latest' / 'per_user_M1000.npz',
                allow_pickle=True)                                              # user_id — строки
    val = pd.read_pickle(Path(cfg.data.data_dir) / 'val_data.df')
    assert np.array_equal(f['user_id'], val['user_id'].to_numpy()), 'порядок пользователей в npz другой'
    r['freq'] = f['recall']
    users = pd.read_pickle(Path(cfg.data.data_dir) / 'users_meta.df').set_index('user_id')
    r['kind'] = users.loc[val['user_id'], 'kind'].to_numpy()
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    os.chdir(ROOT)
    dev = torch.device('cuda')
    rows = []
    for dist, var in DATASETS:
        key = name(dist, var)
        g_csv, ce_csv, one_csv = (pd.read_csv(ROOT / 'checkpoints' / f'{f}.csv').set_index(['данные', 'группа'])
                                  for f in ORACLE[var])
        r = model_recalls(dist, var, args.seeds, dev)
        print(f'{key}: готово', flush=True)
        for gname, (g_g, g_one, kind) in GROUPS.items():
            G, C, O = g_csv.loc[(key, g_g)], ce_csv.loc[(key, g_g)], one_csv.loc[(key, g_one)]
            vlin = max(G['V_lin ≥'], C['V(CE-оптимум)'])
            sel = r['kind'] == kind
            rows.append({'данные': f'{dist}·{var.replace("1.5", "")}', 'группа': gname,
                         'V*': G['V*'], 'лучший v ≥': vlin, 'G ≤': G['V*'] - vlin,
                         'CE-опт.': C['V(CE-оптимум)'], 'MSE-опт.': C['V(μ_w, dot)'],
                         'идеал. 1 сэмпл': O['один сэмпл: ожид.'], 'частоты 1000 точных': O['частоты M=1000: ожид.'],
                         'SASRec CE': np.nanmean(r['sasrec'][sel]),
                         'диффузия 1 сэмпл': np.nanmean(r['one'][sel]),
                         'диффузия частоты 1000': np.nanmean(r['freq'][sel])})
    df = pd.DataFrame(rows).set_index(['группа', 'данные']).sort_index(level=0, sort_remaining=False)
    pd.set_option('display.width', 250)
    print(df.round(3).to_string())
    if args.out:
        df.to_csv(args.out)


if __name__ == '__main__':
    main()
