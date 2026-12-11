"""
Ранжирование по частотам сэмплов (src/frequencies.py) на реальных данных: по умолчанию COSMOS на тексте Qwen
в z-пространстве (configs/toys_temporal/cosmos_text_z_mse.yaml, прогон cosmos_text_z_mse_right) на val toys_temporal.

Для каждого M из сетки — отдельный прогон по всем пользователям val: M сэмплов DDPM на пользователя (шагов —
eval.num_sample_steps конфига). Одни и те же сэмплы округляются до ближайшего товара по dot и по l2: в z-пространстве
нормы товаров разные, и правила дают разные ответы. Выдача — по убыванию счётчика; равные счётчики, в том числе нули,
— группа равных, метрика — матожидание по случайному порядку внутри группы. Товары истории убираются из выдачи,
только если так в конфиге (eval.exclude_seen).

Метрики: NDCG@20, Recall@50 и Recall@50 отдельно по старым ответам (товар был в train) и новым (не было).
Диагностика по сэмплам:
    разных товаров  — сколько товаров получили хотя бы один сэмпл;
    доля главного   — доля сэмплов в самом частом товаре пользователя;
    в истории, новые — доля сэмплов в товарах истории и в товарах, которых нет в train;
    хабы (по всем пользователям) — сколько разных главных товаров на всех и какая доля пользователей у 10 самых частых.
Группы: все и по длине истории.

Лог — в stdout и в <output.dir>/<run_name>/frequencies_<чекпойнт>/log.txt; там же summary.csv и
per_user_M<M>_<округление>.npz. Каждое M — независимый прогон.

    python scripts/real_freq.py --grid 10 100 1000
    python scripts/real_freq.py --grid 10 100 --limit-users 200 --out tmp
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from builders import load_model_config                                                  # noqa: E402
from data import build_dataloaders, new_item_mask                                        # noqa: E402
from frequencies import exclude_seen, sample_counts_by_metric, tie_averaged_metrics      # noqa: E402
from synthetic_freq import Log, fmt                                                      # noqa: E402
from train import EVAL_SEED, seeded                                                      # noqa: E402

DEFAULT_CONFIG = 'configs/toys_temporal/cosmos_text_z_mse.yaml'
GRID = (10, 100, 1_000, 10_000)
ROUNDINGS = ('dot', 'l2')
NDCG_K, RECALL_K = 20, 50
HISTORY_BINS = ((1, 5), (6, 10), (11, 20), (21, 10_000))   # длина истории: границы включительно
TOP_HUBS = 10

log = Log()


@torch.no_grad()
def run_m(model, loader, n_users: int, M: int, num_steps: int, samples_per_call: int, exclude: bool,
          new: torch.Tensor, seed: int, device: torch.device, amp: bool) -> dict[str, dict[str, np.ndarray]]:
    """{округление: значения по пользователям (n_users,)} при M сэмплах на пользователя."""
    n_items = model.items.table.shape[0]
    parts: dict[str, dict[str, list[torch.Tensor]]] = {r: {} for r in ROUNDINGS}
    start = 0
    with seeded(seed, device), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp), \
            tqdm(total=n_users, desc=f'M={M}', unit=' польз.', dynamic_ncols=True) as bar:
        for batch in loader:
            if start >= n_users:
                break
            take = min(batch['history'].shape[0], n_users - start)
            history = batch['history'][:take].to(device)
            mask    = batch['mask'][:take].to(device)
            targets = batch['targets'][:take].to(device)
            real = history < n_items
            is_new = new[targets.clamp(min=0)] & (targets >= 0)

            counts = sample_counts_by_metric(model, history, mask, (M,), num_steps, min(samples_per_call, M), ROUNDINGS)
            for rounding in ROUNDINGS:
                c = counts[rounding][M].float()
                scores = exclude_seen(c, history) if exclude else c
                both = tie_averaged_metrics(scores, targets, (NDCG_K, RECALL_K))
                old_t = tie_averaged_metrics(scores, targets.masked_fill(is_new, -1), (RECALL_K,))
                new_t = tie_averaged_metrics(scores, targets.masked_fill(~is_new, -1), (RECALL_K,))
                top_count, top_item = c.max(1)
                stats = {
                    'ndcg': both[f'NDCG@{NDCG_K}'], 'recall': both[f'Recall@{RECALL_K}'],
                    'recall_old': old_t[f'Recall@{RECALL_K}'], 'recall_new': new_t[f'Recall@{RECALL_K}'],
                    'distinct': (c > 0).sum(1).float(), 'top_share': top_count / M, 'top_item': top_item.float(),
                    'seen': (c.gather(1, history.clamp(max=n_items - 1)) * real).sum(1) / M,
                    'new': c[:, new].sum(1) / M,
                    'history_len': mask.sum(1),
                }
                for key, value in stats.items():
                    parts[rounding].setdefault(key, []).append(value.float().cpu())
            start += take
            bar.update(take)
    return {r: {k: torch.cat(v).numpy() for k, v in p.items()} for r, p in parts.items()}


def summarize(per_user: dict[str, np.ndarray]) -> pd.DataFrame:
    """Средние по группам длины истории; хабы — по всем пользователям группы."""
    hl = per_user['history_len']
    groups = {'все': np.ones(len(hl), dtype=bool),
              **{(f'история {lo}–{hi}' if hi < 10_000 else f'история ≥ {lo}'): (hl >= lo) & (hl <= hi)
                 for lo, hi in HISTORY_BINS}}
    rows = []
    for name, sel in groups.items():
        if not sel.any():
            continue
        mean = lambda key: float(np.nanmean(per_user[key][sel]))
        tops = Counter(per_user['top_item'][sel].astype(int).tolist())
        rows.append({'группа': name, 'польз.': int(sel.sum()),
                     f'NDCG@{NDCG_K}': mean('ndcg'), f'Recall@{RECALL_K}': mean('recall'),
                     f'Recall@{RECALL_K}_old': mean('recall_old'), f'Recall@{RECALL_K}_new': mean('recall_new'),
                     'разных товаров': mean('distinct'), 'доля главного': mean('top_share'),
                     'в истории': mean('seen'), 'новые': mean('new'),
                     'главных разных': len(tops),
                     f'польз. у {TOP_HUBS} частых': sum(n for _, n in tops.most_common(TOP_HUBS)) / int(sel.sum())})
    return pd.DataFrame(rows).set_index('группа')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', nargs='?', type=Path, default=Path(DEFAULT_CONFIG))
    parser.add_argument('--checkpoint', default='latest.pt', help='имя файла в checkpoints/<run_name>/')
    parser.add_argument('--grid', nargs='+', type=int, default=list(GRID), help='значения M по порядку')
    parser.add_argument('--num-steps', type=int, help='шагов DDPM; по умолчанию eval.num_sample_steps конфига')
    parser.add_argument('--users-per-batch', type=int, default=64)
    parser.add_argument('--samples-per-call', type=int, default=250,
                        help='сэмплов на пользователя за один проход денойзера (память: users_per_batch × это строк)')
    parser.add_argument('--limit-users', type=int, help='первые N пользователей val — для быстрой проверки')
    parser.add_argument('--seed', type=int, default=EVAL_SEED)
    parser.add_argument('--bf16', action='store_true', help='сэмплинг под autocast bfloat16 (≈ в 3 раза быстрее)')
    parser.add_argument('--out', type=Path, help='корень для результатов вместо output.dir конфига')
    args = parser.parse_args()

    config = args.config.resolve()
    out_root = args.out.resolve() if args.out else None
    os.chdir(ROOT)                                       # пути в yaml — от корня проекта
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    spec, cfg = load_model_config(config)
    ckpt_path = Path(cfg.output.dir) / cfg.output.run_name / args.checkpoint
    out_dir = (out_root or Path(cfg.output.dir)) / cfg.output.run_name / f'frequencies_{Path(args.checkpoint).stem}'
    log.to(out_dir / 'log.txt')

    model = spec.build(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    if not hasattr(model, 'sample_many'):
        raise ValueError(f'{config}: {type(model).__name__} не генеративная модель — частоты не определены')

    loader = build_dataloaders(cfg.data.data_dir, batch_size=args.users_per_batch, num_workers=0,
                               seq_len=cfg.data.max_seq_len, padding_idx=cfg.data.padding_idx, splits=('val',),
                               pin_memory=device.type == 'cuda')['val']
    n_total = len(loader.dataset)
    n_users = min(args.limit_users or n_total, n_total)
    n_items = cfg.data.n_items
    new = new_item_mask(cfg.data.data_dir, n_items).to(device)
    num_steps = args.num_steps or cfg.eval.num_sample_steps
    norms = model.items.table.norm(dim=-1)
    ds = loader.dataset

    log(f'\n{"=" * 100}\n{config.stem} → {cfg.output.run_name}  ({time.strftime("%Y-%m-%d %H:%M")})\n{"=" * 100}')
    log(f'Конфиг:     {config}')
    log(f'Чекпойнт:   {ckpt_path} (эпоха {ckpt.get("epoch", "?")})')
    log(f'Данные:     {cfg.data.data_dir}, val: пользователей {n_users:,} из {n_total:,}; история — в среднем '
        f'{ds.len_seq[:n_users].mean():.1f}, медиана {np.median(ds.len_seq[:n_users]):.0f}, окно {cfg.data.max_seq_len}; '
        f'ответов в среднем {(ds.targets[:n_users] >= 0).sum(1).mean():.2f}')
    log(f'            товаров {n_items:,}, нет в train {int(new.sum()):,}; нормы товаров: '
        f'{norms.mean():.2f} ± {norms.std():.2f} (min {norms.min():.2f}, max {norms.max():.2f})')
    log(f'Модель:     {type(model).__name__}, d={model.d_emb}, {model.process.config()}, loss={model.loss}, '
        f'шагов сэмплинга {num_steps}; ретривал на обучении — {model.retrieval_metric}')
    log(f'Оценка:     M ∈ {list(args.grid)}; округление {list(ROUNDINGS)} по одним сэмплам; NDCG@{NDCG_K}, '
        f'Recall@{RECALL_K} (+ old/new) — матожидание по порядку внутри групп равных; товары истории '
        f'{"вне выдачи" if cfg.eval.exclude_seen else "в выдаче (eval.exclude_seen: false)"}')
    log(f'Батч:       {args.users_per_batch} пользователей, до {args.samples_per_call} сэмплов за вызов; '
        f'{"bf16" if args.bf16 else "fp32"}; сид {args.seed}; '
        f'{torch.cuda.get_device_name() if device.type == "cuda" else device}')
    log(f'Результаты: {out_dir}')

    summaries = []
    for M in args.grid:
        log(f'\n{"-" * 40} M = {M:,} {"-" * 40}')
        t0 = time.time()
        per_rounding = run_m(model, loader, n_users, M, num_steps, args.samples_per_call, cfg.eval.exclude_seen,
                             new, args.seed, device, args.bf16)
        for rounding, per_user in per_rounding.items():
            table = summarize(per_user)
            log(f'\nОкругление {rounding}:')
            log(fmt(table))
            np.savez(out_dir / f'per_user_M{M}_{rounding}.npz', **per_user)
            summaries.append(table.reset_index().assign(M=M, rounding=rounding))
        log(f'время: {time.time() - t0:.1f} с')
        pd.concat(summaries).to_csv(out_dir / 'summary.csv', index=False)

    overview = pd.concat(summaries)
    overview = overview[overview['группа'] == 'все'].set_index(['rounding', 'M'])
    log(f'\nИтог по M (все пользователи):')
    log(fmt(overview[[f'NDCG@{NDCG_K}', f'Recall@{RECALL_K}', f'Recall@{RECALL_K}_old', f'Recall@{RECALL_K}_new',
                      'разных товаров', 'доля главного', 'главных разных', f'польз. у {TOP_HUBS} частых']]))


if __name__ == '__main__':
    main()
