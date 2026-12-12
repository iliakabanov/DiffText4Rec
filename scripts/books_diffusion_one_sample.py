"""
COSMOS на Books: выдача по одному непрерывному сэмплу при разных метриках близости.

Для каждого пользователя — S сэмплов DDPM (шагов — eval.num_sample_steps конфига) в пространстве товаров модели
(z: Qwen, центрирование, общий std). Для каждого сэмпла и каждой метрики (dot, cosine, l2) — 50 ближайших книг;
Recall@50 по собственным ответам, среднее по сэмплам. Дополнительно — выдача как в eval COSMOS: первые 10 сэмплов
по 5 ближайших книг (объединение без повторов).

В пространстве Qwen (‖e‖ = 1) все три метрики ранжируют одинаково и совпадают с l2 в z; dot и cosine в z отличаются
тем, как учитывают норму книги ‖z_j‖ (dot тянет к нетипичным книгам с большой нормой, l2 — к типичным с малой,
cosine нормы не видит). Разница между метриками показывает, где лежат сэмплы: около книг (метрики согласны) или
ближе к центру облака (расходятся). Диагностика: норма сэмпла против норм книг, косинус сэмпла с ближайшей книгой,
пересечение выдач разных метрик.

Пользователи — те же, что в val_ce_vs_sample_knn.py и books_diffusion_p.py: np.random.default_rng(--seed).choice(U, --users).

    python scripts/books_diffusion_one_sample.py --checkpoint best.pt
    python scripts/books_diffusion_one_sample.py --checkpoint latest.pt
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
from data import build_dataloaders                                            # noqa: E402
from models.dreamrec import retrieve                                          # noqa: E402
from train import EVAL_SEED, seeded                                           # noqa: E402

DEFAULT_CONFIG = 'configs/books_temporal/cosmos_text_z_mse.yaml'
METRICS = ('dot', 'cosine', 'l2')
K_TOP = 50


def recall(top: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """top (B, L) — выдача, targets (B, T) с −1 на свободных местах → доля ответов в выдаче (B,)."""
    real = targets >= 0
    hit = (top[:, :, None] == targets[:, None, :]).any(1) & real
    return hit.sum(1) / real.sum(1).clamp(min=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', nargs='?', type=Path, default=Path(DEFAULT_CONFIG))
    parser.add_argument('--checkpoint', default='best.pt', help='имя файла в <output.dir>/<run_name>/')
    parser.add_argument('--samples', type=int, default=20, help='сэмплов на пользователя (≥ 10 для выдачи 10 × 5)')
    parser.add_argument('--users', type=int, default=1000)
    parser.add_argument('--all-users', action='store_true')
    parser.add_argument('--seed', type=int, default=0, help='выбор пользователей; как в val_ce_vs_sample_knn.py')
    parser.add_argument('--sample-seed', type=int, default=EVAL_SEED)
    parser.add_argument('--num-steps', type=int, help='шагов DDPM; по умолчанию eval.num_sample_steps конфига')
    parser.add_argument('--users-per-batch', type=int, default=64)
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--random-init', action='store_true', help='без чекпойнта — только проверка кода')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()

    config = args.config.resolve()
    os.chdir(ROOT)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    spec, cfg = load_model_config(config)
    run_dir = Path(cfg.output.dir) / cfg.output.run_name
    out = args.out or run_dir / f'one_sample_{Path(args.checkpoint).stem}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)

    model = spec.build(cfg).to(device)
    epoch = 'случайная инициализация'
    if not args.random_init:
        ckpt = torch.load(run_dir / args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        epoch = ckpt.get('epoch', '?')
    model.eval()
    items = model.items.table                                                     # (N, d) — пространство модели
    item_norm = items.norm(dim=1)

    ds = build_dataloaders(cfg.data.data_dir, batch_size=1, num_workers=0, seq_len=cfg.data.max_seq_len,
                           padding_idx=cfg.data.padding_idx, splits=('val',), pin_memory=False)['val'].dataset
    U = len(ds)
    users = np.arange(U) if args.all_users else np.random.default_rng(args.seed).choice(U, min(args.users, U), replace=False)
    loader = DataLoader(Subset(ds, users.tolist()), batch_size=args.users_per_batch, shuffle=False, num_workers=0)
    num_steps = args.num_steps or cfg.eval.num_sample_steps
    S = args.samples
    print(f'{config.stem} → {cfg.output.run_name}, {args.checkpoint} (эпоха {epoch}); пользователей {len(users):,}; '
          f'сэмплов {S}; шагов {num_steps}; нормы книг {item_norm.mean():.2f} ± {item_norm.std():.2f}', flush=True)

    rows = []
    t0 = time.time()
    with torch.no_grad(), seeded(args.sample_seed, device), \
            torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16), \
            tqdm(total=len(users), unit=' польз.', dynamic_ncols=True) as bar:
        for batch in loader:
            history = batch['history'].to(device)
            mask = batch['mask'].to(device)
            targets = batch['targets'].to(device)
            B = history.shape[0]
            x = model.sample_many(history, mask, S, num_steps).float()             # (S, B, d)
            flat = x.reshape(S * B, -1)
            tgt = targets[None].expand(S, -1, -1).reshape(S * B, -1)
            tops = {m: retrieve(flat, items, m, K_TOP) for m in METRICS}            # (S·B, 50)
            per = {}
            for m in METRICS:
                per[f'Recall@50: {m}'] = recall(tops[m], tgt).view(S, B).mean(0)
                t5 = tops[m].view(S, B, K_TOP)[:min(10, S), :, :5].permute(1, 0, 2).reshape(B, -1)   # 10 × 5
                per[f'Recall@50 (10×5): {m}'] = recall(t5, targets)
            nearest = tops['l2'][:, 0]
            per['норма сэмпла'] = flat.norm(dim=1).view(S, B).mean(0)
            per['cos с ближайшей книгой'] = torch.nn.functional.cosine_similarity(flat, items[nearest], dim=1).view(S, B).mean(0)
            for a, b in (('l2', 'dot'), ('l2', 'cosine'), ('dot', 'cosine')):
                inter = (tops[a][:, :, None] == tops[b][:, None, :]).any(2).float().mean(1)
                per[f'общих в top-50: {a}∩{b}'] = inter.view(S, B).mean(0)
            start = len(rows)
            for b in range(B):
                rows.append({'польз.': int(users[start + b]), **{k: v[b].item() for k, v in per.items()}})
            bar.update(B)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    pd.set_option('display.width', 250)
    s = df.drop(columns='польз.').mean()
    tab = pd.DataFrame({'1 сэмпл, top-50': [s[f'Recall@50: {m}'] * 100 for m in METRICS],
                        '10 сэмплов × 5': [s[f'Recall@50 (10×5): {m}'] * 100 for m in METRICS]}, index=list(METRICS))
    print(f'\nRecall@50 по собственным ответам, % ({args.checkpoint})')
    print(tab.round(2).to_string())
    print(f'\nНорма сэмпла {s["норма сэмпла"]:.2f} (книги {item_norm.mean():.2f} ± {item_norm.std():.2f}); '
          f'косинус сэмпла с ближайшей книгой {s["cos с ближайшей книгой"]:.3f}')
    print('Общих книг в top-50 разных метрик: ' + ', '.join(f'{k.split(": ")[1]} {s[k]:.0%}' for k in s.index if k.startswith('общих')))
    print(f'время {time.time() - t0:.0f} с → {out}')


if __name__ == '__main__':
    main()
