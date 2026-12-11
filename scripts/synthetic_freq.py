"""
Ранжирование по частотам сэмплов (src/frequencies.py) на равномерной синтетике: COSMOS на synthetic_between_uniform
(основной: помеха M на биссектрисе мод) и synthetic_random_uniform (контроль: помеха вне мод, все методы у потолка).

Для каждого M из сетки — отдельный прогон по всем пользователям val: M сэмплов DDPM на пользователя (шагов —
eval.num_sample_steps конфига), округление до ближайшего товара по model.retrieval_metric (на сфере — dot),
выдача по убыванию счётчика. Равные счётчики, в том числе нули, — группа равных: метрика — матожидание по случайному
порядку внутри группы. Товары истории вне выдачи (exclude_seen, как в configs/synthetic).

Метрики: NDCG@20 и Recall@50. Диагностика по сэмплам (до исключения истории):
    разных товаров — сколько товаров получили хотя бы один сэмпл;
    в истории, новые — доля сэмплов, попавших в товары истории и в товары, которых нет в train;
    в A, в B, в M, прочие — доля сэмплов в кластерах своей тройки у двухмодальных; обе моды — доля двухмодальных,
                      у которых в A и в B не меньше 10 % сэмплов; своя мода — то же у одномодальных.

Лог — в stdout и в <output.dir>/<run_name>/frequencies_<чекпойнт>/log.txt; там же summary.csv (средние по группам
для каждого M, обновляется после каждого M) и per_user_M<M>.npz (значения по пользователям — для бутстрепа).
Каждое M — независимый прогон (не префикс общего): сэмплов на пользователя всего 10 + 100 + 1 000 + 10 000.

    python scripts/synthetic_freq.py
    python scripts/synthetic_freq.py configs/synthetic/cosmos_between_uniform.yaml --grid 10 100 --limit-users 1000 --out tmp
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
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from builders import load_model_config                                   # noqa: E402
from data import build_dataloaders                                        # noqa: E402
from frequencies import exclude_seen, sample_counts, tie_averaged_metrics  # noqa: E402
from synthetic_checks import groups, load                                 # noqa: E402
from train import EVAL_SEED, seeded                                       # noqa: E402

DEFAULT_CONFIGS = ('configs/synthetic/cosmos_between_uniform.yaml', 'configs/synthetic/cosmos_random_uniform.yaml')
GRID = (10, 100, 1_000, 10_000)
NDCG_K, RECALL_K = 20, 50
BOTH_MODES = 0.1            # «обе моды»: в A и в B не меньше этой доли сэмплов


class Log:
    """print в stdout и в файл (файл подключается, когда известна папка прогона)."""

    def __init__(self):
        self.file = None

    def to(self, path: Path) -> None:
        if self.file:
            self.file.close()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, 'a', encoding='utf-8')

    def __call__(self, msg: str = '') -> None:
        print(msg, flush=True)
        if self.file:
            self.file.write(msg + '\n')
            self.file.flush()


log = Log()


# --------------------------------------------------------------------------- #
# Один прогон по пользователям при заданном M
# --------------------------------------------------------------------------- #

@torch.no_grad()
def run_m(model, loader, ds: dict, n_users: int, M: int, num_steps: int, samples_per_call: int,
          seed: int, device: torch.device) -> dict[str, np.ndarray]:
    """Значения по пользователям (n_users,) при M сэмплах на пользователя."""
    n_items = model.items.table.shape[0]
    item_cluster = torch.as_tensor(ds['items']['cluster'].to_numpy().copy(), device=device)
    n_clusters = int(item_cluster.max()) + 1
    new = ds['new'].to(device)
    clusters = ds['users']['clusters']
    own_a = torch.tensor([c[0] for c in clusters], device=device)                       # мода A или своя мода
    own_b = torch.tensor([c[1] if len(c) > 1 else -1 for c in clusters], device=device)  # −1 у одномодальных

    parts: dict[str, list[torch.Tensor]] = {}
    start = 0
    with seeded(seed, device), tqdm(total=n_users, desc=f'M={M}', unit=' польз.', dynamic_ncols=True) as bar:
        for batch in loader:
            if start >= n_users:
                break
            take = min(batch['history'].shape[0], n_users - start)
            history = batch['history'][:take].to(device)
            mask    = batch['mask'][:take].to(device)
            targets = batch['targets'][:take].to(device)

            counts = sample_counts(model, history, mask, (M,), num_steps, min(samples_per_call, M))[M]
            c = counts.float()
            metrics = tie_averaged_metrics(exclude_seen(c, history), targets, (NDCG_K, RECALL_K))

            mass = torch.zeros(take, n_clusters, device=device).index_add_(1, item_cluster, c) / M
            a, b = own_a[start:start + take], own_b[start:start + take]
            bi = b >= 0
            nan = torch.full((take,), float('nan'), device=device)
            real = history < n_items                                                     # padding — n_items
            stats = {
                'ndcg': metrics[f'NDCG@{NDCG_K}'],
                'recall': metrics[f'Recall@{RECALL_K}'],
                'distinct': (counts > 0).sum(1).float(),
                'seen': (c.gather(1, history.clamp(max=n_items - 1)) * real).sum(1) / M,
                'new': c[:, new].sum(1) / M,
                'mass_a': mass.gather(1, a[:, None])[:, 0],                              # у одномодальных — своя мода
                'mass_b': torch.where(bi, mass.gather(1, b.clamp(min=0)[:, None])[:, 0], nan),
                'mass_m': torch.where(bi, mass.gather(1, (b + 1).clamp(min=0)[:, None])[:, 0], nan),  # тройка: A, B, M подряд
            }
            for key, value in stats.items():
                parts.setdefault(key, []).append(value.cpu())
            start += take
            bar.update(take)
    return {key: torch.cat(values).numpy() for key, values in parts.items()}


def summarize(per_user: dict[str, np.ndarray], users: pd.DataFrame) -> pd.DataFrame:
    """Средние по группам: все, двухмодальные по Δ и все, одномодальные."""
    rows = []
    for name, sel in {'все': np.ones(len(users), dtype=bool), **groups(users)}.items():
        mean = lambda key: float(np.nanmean(per_user[key][sel]))
        row = {'группа': name, 'польз.': int(sel.sum()),
               f'NDCG@{NDCG_K}': mean('ndcg'), f'Recall@{RECALL_K}': mean('recall'),
               'разных товаров': mean('distinct'), 'в истории': mean('seen'), 'новые': mean('new')}
        if name == 'одномод.':
            row['своя мода'] = mean('mass_a')
        elif name != 'все':
            pa, pb, pm = per_user['mass_a'][sel], per_user['mass_b'][sel], per_user['mass_m'][sel]
            row.update({'в A': pa.mean(), 'в B': pb.mean(), 'в M': pm.mean(),
                        'прочие': float(np.mean(1 - pa - pb - pm)),
                        'обе моды': float(np.mean((pa >= BOTH_MODES) & (pb >= BOTH_MODES)))})
        rows.append(row)
    return pd.DataFrame(rows).set_index('группа')


def fmt(df: pd.DataFrame) -> str:
    return df.to_string(float_format=lambda x: f'{x:.4f}', na_rep='—')


# --------------------------------------------------------------------------- #
# Модель целиком
# --------------------------------------------------------------------------- #

def evaluate_config(config: Path, args, device: torch.device) -> pd.DataFrame:
    spec, cfg = load_model_config(config)
    ckpt_path = Path(cfg.output.dir) / cfg.output.run_name / args.checkpoint
    if not ckpt_path.exists():
        log(f'\n{config.stem}: нет {ckpt_path} — пропускаю')
        return pd.DataFrame()
    out_dir = (args.out or Path(cfg.output.dir)) / cfg.output.run_name / f'frequencies_{Path(args.checkpoint).stem}'
    log.to(out_dir / 'log.txt')

    model = spec.build(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    if not hasattr(model, 'sample_many'):
        raise ValueError(f'{config}: {type(model).__name__} не генеративная модель — частоты не определены')

    ds = load(Path(cfg.data.data_dir))
    n_users = min(args.limit_users or len(ds['val']), len(ds['val']))
    users = ds['users'].iloc[:n_users].reset_index(drop=True)
    num_steps = args.num_steps or cfg.eval.num_sample_steps
    loader = build_dataloaders(cfg.data.data_dir, batch_size=args.users_per_batch, num_workers=0,
                               seq_len=cfg.data.max_seq_len, padding_idx=cfg.data.padding_idx, splits=('val',),
                               pin_memory=device.type == 'cuda')['val']
    p = ds['params']
    n_bi = int((users['kind'] == 'bimodal').sum())

    log(f'\n{"=" * 100}\n{config.stem}  ({time.strftime("%Y-%m-%d %H:%M")})\n{"=" * 100}')
    log(f'Конфиг:     {config}')
    log(f'Чекпойнт:   {ckpt_path} (эпоха {ckpt.get("epoch", "?")})')
    log(f'Данные:     {cfg.data.data_dir}: distractor={p["distractor"]}, κ={p["kappa"]}, d={p["d"]}')
    log(f'            пользователей {n_users:,} из {len(ds["val"]):,} (двухмодальных {n_bi:,}, '
        f'одномодальных {n_users - n_bi:,}); история {p["history_len"]}, ответов {p["n_answers"]}')
    log(f'            товаров {len(ds["emb"]):,}, нет в train {int(ds["new"].sum()):,}')
    log(f'Модель:     {type(model).__name__}, {model.process.config()}, loss={model.loss}, '
        f'шагов сэмплинга {num_steps}, округление {model.retrieval_metric}')
    log(f'Оценка:     M ∈ {list(args.grid)}; NDCG@{NDCG_K}, Recall@{RECALL_K} — матожидание по порядку внутри '
        f'групп равных; товары истории вне выдачи')
    log(f'Батч:       {args.users_per_batch} пользователей, до {args.samples_per_call} сэмплов за вызов; '
        f'сид {args.seed}; {torch.cuda.get_device_name() if device.type == "cuda" else device}')
    log(f'Результаты: {out_dir}')

    summaries = []
    for M in args.grid:
        log(f'\n{"-" * 40} M = {M:,} {"-" * 40}')
        t0 = time.time()
        per_user = run_m(model, loader, ds, n_users, M, num_steps, args.samples_per_call, args.seed, device)
        table = summarize(per_user, users)
        log(fmt(table))
        log(f'время: {time.time() - t0:.1f} с')

        np.savez(out_dir / f'per_user_M{M}.npz', user_id=ds['val']['user_id'].to_numpy()[:n_users], **per_user)
        summaries.append(table.reset_index().assign(M=M))
        pd.concat(summaries).to_csv(out_dir / 'summary.csv', index=False)

    overview = pd.concat(summaries)
    pivot = overview.pivot_table(index='M', columns='группа', values=[f'NDCG@{NDCG_K}', f'Recall@{RECALL_K}'],
                                 sort=False)[[(m, g) for m in (f'NDCG@{NDCG_K}', f'Recall@{RECALL_K}')
                                              for g in ('все', 'двухмод. все', 'одномод.')]]
    pivot[('сэмплов в M', 'двухмод. все')] = overview[overview['группа'] == 'двухмод. все'].set_index('M')['в M']
    log(f'\nИтог по M ({config.stem}):')
    log(fmt(pivot))
    return overview.assign(model=config.stem)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('configs', nargs='*', type=Path, default=[Path(c) for c in DEFAULT_CONFIGS])
    parser.add_argument('--checkpoint', default='latest.pt', help='имя файла в checkpoints/<run_name>/')
    parser.add_argument('--grid', nargs='+', type=int, default=list(GRID), help='значения M по порядку')
    parser.add_argument('--num-steps', type=int, help='шагов DDPM; по умолчанию eval.num_sample_steps конфига')
    parser.add_argument('--users-per-batch', type=int, default=512)
    parser.add_argument('--samples-per-call', type=int, default=1000,
                        help='сэмплов на пользователя за один проход денойзера (память: users_per_batch × это)')
    parser.add_argument('--limit-users', type=int, help='первые N пользователей val — для быстрой проверки')
    parser.add_argument('--seed', type=int, default=EVAL_SEED)
    parser.add_argument('--out', type=Path, help='корень для результатов вместо output.dir конфига')
    args = parser.parse_args()

    configs = [c.resolve() for c in args.configs]
    if args.out is not None:
        args.out = args.out.resolve()
    os.chdir(ROOT)                                       # пути в yaml — от корня проекта
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for config in configs:
        evaluate_config(config, args, device)


if __name__ == '__main__':
    main()
