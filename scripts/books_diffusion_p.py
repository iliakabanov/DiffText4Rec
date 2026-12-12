"""
Распределение следующего товара, которое выучила диффузия (COSMOS) на Books: оценка p̂(· | h) по M сэмплам.

Для каждого пользователя val — M сэмплов DDPM (шагов — eval.num_sample_steps конфига); каждый сэмпл округляется до
ближайшего товара (по умолчанию по l2, dot и cosine — одни и те же сэмплы), p̂_i = (число сэмплов в товаре i) / M.
Это оценка распределения выученного сэмплера после округления до товара (src/frequencies.py).

Пользователи — те же, что в scripts/val_ce_vs_sample_knn.py: np.random.default_rng(--seed).choice(U, --users),
порядок строк val_data.df (или все пользователи val с --all-users).

Выход (--out, по умолчанию <output.dir>/<run_name>/diffusion_p_<чекпойнт>_M<M>.npz) — разреженно по пользователям:
  users                — номера строк val;
  <округление>_ptr     — (n_users + 1,) границы пользователя в массивах ниже;
  <округление>_item    — товары с ненулевым счётчиком;
  <округление>_count   — их счётчики (сумма по пользователю = M).
Загрузка: load_diffusion_p(path, rounding) → {строка val: (товары, вероятности)}.

Сводка в stdout: разных товаров, доля главного, масса 50 самых вероятных (= V* для p̂), энтропия, доля в товарах
истории и в новых товарах, Recall@50 выдачи по частотам по собственным ответам (матожидание по порядку внутри
групп равных).

    python scripts/books_diffusion_p.py                                   # COSMOS books, latest.pt, M = 10⁴, 1000 польз.
    python scripts/books_diffusion_p.py --users 64 --M 1000 --bf16        # быстрая проверка
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from builders import load_model_config                                       # noqa: E402
from data import build_dataloaders, new_item_mask                             # noqa: E402
from frequencies import sample_counts_by_metric, tie_averaged_metrics         # noqa: E402
from train import EVAL_SEED, seeded                                           # noqa: E402

DEFAULT_CONFIG = 'configs/books_temporal/cosmos_text_z_mse.yaml'
K_TOP = 50


def load_diffusion_p(path: str | Path, rounding: str = 'l2') -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{строка val: (товары, вероятности)} из npz, сохранённого этим скриптом."""
    z = np.load(path)
    ptr, item, count = z[f'{rounding}_ptr'], z[f'{rounding}_item'], z[f'{rounding}_count']
    out = {}
    for j, u in enumerate(z['users']):
        c = count[ptr[j]:ptr[j + 1]].astype(np.float64)
        out[int(u)] = (item[ptr[j]:ptr[j + 1]], c / c.sum())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', nargs='?', type=Path, default=Path(DEFAULT_CONFIG))
    parser.add_argument('--checkpoint', default='latest.pt', help='имя файла в <output.dir>/<run_name>/ (у COSMOS — latest)')
    parser.add_argument('--M', type=int, default=10_000, help='сэмплов на пользователя')
    parser.add_argument('--users', type=int, default=1000, help='сколько пользователей val (как в val_ce_vs_sample_knn.py)')
    parser.add_argument('--all-users', action='store_true', help='все пользователи val')
    parser.add_argument('--select', choices=['all', 'multi'], default='all',
                        help='multi — пользователи с ≥ 2 ответами, как в val_ce_vs_sample.py')
    parser.add_argument('--seed', type=int, default=0, help='выбор пользователей; должен совпадать с val_ce_vs_sample_knn.py')
    parser.add_argument('--sample-seed', type=int, default=EVAL_SEED)
    parser.add_argument('--roundings', nargs='+', default=['l2', 'dot', 'cosine'], choices=['l2', 'dot', 'cosine'])
    parser.add_argument('--num-steps', type=int, help='шагов DDPM; по умолчанию eval.num_sample_steps конфига')
    parser.add_argument('--users-per-batch', type=int, default=32)
    parser.add_argument('--samples-per-call', type=int, default=500,
                        help='сэмплов на пользователя за проход денойзера (память: users_per_batch × это строк)')
    parser.add_argument('--bf16', action='store_true', help='сэмплинг под autocast bfloat16')
    parser.add_argument('--random-init', action='store_true', help='без чекпойнта — только проверка кода')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()

    config = args.config.resolve()
    os.chdir(ROOT)                                                     # пути в yaml — от корня проекта
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    spec, cfg = load_model_config(config)
    run_dir = Path(cfg.output.dir) / cfg.output.run_name
    suffix = '_multi' if args.select == 'multi' and not args.all_users else ''
    out = args.out or run_dir / f'diffusion_p_{Path(args.checkpoint).stem}_M{args.M}{suffix}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)

    model = spec.build(cfg).to(device)
    if not args.random_init:
        ckpt = torch.load(run_dir / args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        epoch = ckpt.get('epoch', '?')
    else:
        epoch = 'случайная инициализация'
    model.eval()
    if not hasattr(model, 'sample_many'):
        raise ValueError(f'{config}: {type(model).__name__} не генеративная модель')

    ds = build_dataloaders(cfg.data.data_dir, batch_size=1, num_workers=0, seq_len=cfg.data.max_seq_len,
                           padding_idx=cfg.data.padding_idx, splits=('val',), pin_memory=False)['val'].dataset
    U = len(ds)
    if args.all_users:
        users = np.arange(U)
    elif args.select == 'multi':                       # как основная группа val_ce_vs_sample.py: пользователи с ≥ 2 ответами
        idx = np.flatnonzero((ds.targets >= 0).sum(1) >= 2)
        users = idx[np.random.default_rng(args.seed).choice(len(idx), min(args.users, len(idx)), replace=False)]
    else:
        users = np.random.default_rng(args.seed).choice(U, min(args.users, U), replace=False)
    loader = DataLoader(Subset(ds, users.tolist()), batch_size=args.users_per_batch, shuffle=False, num_workers=0)
    n_items = cfg.data.n_items
    new = new_item_mask(cfg.data.data_dir, n_items).to(device)
    num_steps = args.num_steps or cfg.eval.num_sample_steps

    print(f'{config.stem} → {cfg.output.run_name}, чекпойнт {args.checkpoint} (эпоха {epoch}); пользователей {len(users):,} '
          f'из {U:,}; M = {args.M:,}; шагов {num_steps}; округление {args.roundings}; '
          f'{"bf16" if args.bf16 else "fp32"}; {torch.cuda.get_device_name() if device.type == "cuda" else device}', flush=True)

    sparse = {r: ([0], [], []) for r in args.roundings}
    stats = {r: [] for r in args.roundings}
    t0 = time.time()
    with seeded(args.sample_seed, device), torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16), \
            tqdm(total=len(users), unit=' польз.', dynamic_ncols=True) as bar:
        for batch in loader:
            history = batch['history'].to(device)
            mask = batch['mask'].to(device)
            targets = batch['targets'].to(device)
            real = history < n_items
            counts = sample_counts_by_metric(model, history, mask, (args.M,), num_steps,
                                             min(args.samples_per_call, args.M), args.roundings)
            for r in args.roundings:
                c = counts[r][args.M]                                                     # (B, n_items) int32
                p = c.float() / args.M
                rec = tie_averaged_metrics(c.float(), targets, (K_TOP,))[f'Recall@{K_TOP}']
                ent = -(p * p.clamp(min=1e-12).log()).sum(1)
                seen = torch.zeros_like(p, dtype=torch.bool).scatter_(1, history.clamp(max=n_items - 1), real)
                stats[r].append(torch.stack([
                    (c > 0).sum(1).float(), p.max(1).values, p.topk(K_TOP, 1).values.sum(1), ent,
                    (p * seen).sum(1), p[:, new].sum(1), rec], 1).cpu())
                ptr, items_, cnt_ = sparse[r]
                for b in range(c.shape[0]):
                    nz = c[b].nonzero().squeeze(1)
                    items_.append(nz.cpu().numpy().astype(np.int32))
                    cnt_.append(c[b, nz].cpu().numpy().astype(np.int32))
                    ptr.append(ptr[-1] + len(nz))
            bar.update(history.shape[0])

    save = {'users': users.astype(np.int64), 'M': np.int64(args.M), 'precision': np.array('bf16' if args.bf16 else 'fp32'),
            'checkpoint': np.array(str(args.checkpoint)), 'num_steps': np.int64(num_steps)}
    for r, (ptr, items_, cnt_) in sparse.items():
        save[f'{r}_ptr'] = np.asarray(ptr, dtype=np.int64)
        save[f'{r}_item'] = np.concatenate(items_)
        save[f'{r}_count'] = np.concatenate(cnt_)
    np.savez_compressed(out, **save)

    cols = ['разных товаров', 'доля главного', f'масса top-{K_TOP} (V*)', 'энтропия, нат', 'в истории', 'новые',
            f'Recall@{K_TOP} (свои ответы)']
    rows = []
    for r in args.roundings:
        s = torch.cat(stats[r]).numpy()
        rows.append({'округление': r, **{c: float(np.nanmean(s[:, j])) for j, c in enumerate(cols)}})
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    print(pd.DataFrame(rows).set_index('округление').round(4).to_string())
    print(f'время {time.time() - t0:.0f} с → {out}')


if __name__ == '__main__':
    main()
