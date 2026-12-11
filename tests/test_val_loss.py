"""
Val loss (train._mean_loss) и выбор best.pt по eval.select_metric, в том числе по val_loss.

    pytest tests/test_val_loss.py
"""
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from builders import load_model_config
from models.sasrec import SASRec
from train import _mean_loss, fit, selectable_metrics

N_ITEMS = 20


def _model(train_prefixes=True):
    torch.manual_seed(0)
    return SASRec(n_items=N_ITEMS, padding_idx=N_ITEMS, d_model=8, n_heads=2, n_layers=1, d_ff=8, max_seq_len=5,
                  loss='ce', retrieval_metric='dot', train_prefixes=train_prefixes).eval()


def _rows():
    h = torch.tensor([[N_ITEMS, 1, 2, 3, 4], [5, 6, 7, 8, 9], [N_ITEMS, N_ITEMS, 10, 11, 12]])
    return [{'history': h[i], 'mask': (h[i] != N_ITEMS).float(), 'target': torch.tensor(t[0]),
             'targets': torch.tensor(t)} for i, t in enumerate([[13, 14, -1], [15, 16, 17], [3, 18, -1]])]


def test_val_loss_is_history_to_first_answer_without_prefixes():
    """Одно слагаемое на строку: вся история → первый ответ F_u; префиксы истории в лосс не входят."""
    model, rows = _model(), _rows()
    loss = _mean_loss(model, DataLoader(rows, batch_size=2), torch.device('cpu'), False, exclude_seen=False)
    ref = _model(train_prefixes=False)
    h = torch.stack([r['history'] for r in rows]); m = torch.stack([r['mask'] for r in rows])
    with torch.no_grad():
        expected = ref.compute_loss(h, torch.tensor([13, 15, 3]), m).item()
    assert loss == pytest.approx(expected, rel=1e-5)
    assert model.train_prefixes                            # флаг модели восстановлен


def test_val_loss_exclude_seen_takes_first_unseen_answer():
    """У третьей строки первый ответ 11 уже есть во входе — берётся следующий, 18; у остальных строк — первый."""
    rows = _rows()
    rows[2]['targets'] = torch.tensor([11, 18, -1])        # 11 уже во входе третьей строки → берётся 18
    model = _model()
    loss = _mean_loss(model, DataLoader(rows, batch_size=3), torch.device('cpu'), False, exclude_seen=True)
    ref = _model(train_prefixes=False)
    h = torch.stack([r['history'] for r in rows]); m = torch.stack([r['mask'] for r in rows])
    with torch.no_grad():
        expected = ref.compute_loss(h, torch.tensor([13, 15, 18]), m).item()
    assert loss == pytest.approx(expected, rel=1e-5)


@pytest.fixture
def config(tmp_path):
    seqs = [[(3 * u + j) % N_ITEMS for j in range(6)] for u in range(24)]
    pd.DataFrame({'seq': [s[:-1] for s in seqs], 'len_seq': [5] * 24, 'next': [s[-1] for s in seqs]}) \
        .to_pickle(tmp_path / 'train_data.df')
    pd.DataFrame({'seq': [s[:5] for s in seqs[:8]], 'len_seq': [5] * 8, 'next': [s[5] for s in seqs[:8]],
                  'targets': [[s[5], (s[5] + 1) % N_ITEMS] for s in seqs[:8]]}).to_pickle(tmp_path / 'val_data.df')

    def write(select_metric, retrieval_metrics=()):
        cfg = {
            'seed': 0, 'model_type': 'sasrec',
            'data': {'data_dir': str(tmp_path), 'padding_idx': N_ITEMS, 'n_items': N_ITEMS, 'batch_size': 8,
                     'num_workers': 0, 'max_seq_len': 5},
            'model': {'d_model': 8, 'n_heads': 2, 'n_layers': 1, 'd_ff': 8, 'dropout': 0.0, 'tie_weights': True,
                      'loss': 'ce', 'neg_ratio': 4, 'temperature': 1.0, 'retrieval_metric': 'dot',
                      'train_prefixes': True},
            'optimizer': {'name': 'adam', 'lr': 3e-2, 'weight_decay': 0.0, 'grad_clip': 1.0, 'num_epochs': 6,
                          'warmup_epochs': 0, 'ema_decay': None},
            'eval': {'every_epochs': 1, 'top_k': [5], 'select_metric': select_metric,
                     'retrieval_metrics': list(retrieval_metrics)},
            'output': {'dir': str(tmp_path), 'run_name': f'run_{select_metric.replace("/", "_")}'},
        }
        path = tmp_path / 'cfg.yaml'
        path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
        return load_model_config(path)
    return write


def test_selectable_metrics_include_val_loss_and_prefixed(config):
    _, cfg = config('NDCG@5', retrieval_metrics=('cosine',))
    names = selectable_metrics(cfg)
    assert 'val_loss' in names and 'NDCG@5' in names and 'cosine/Recall@5' in names
    assert 'cosine/NDCG@5' not in names                    # у дополнительных ретривалов — только Recall@K
    assert 'l2/Recall@5' not in names                      # ретривала нет в eval.retrieval_metrics


@pytest.mark.parametrize('select, best', [('val_loss', min), ('NDCG@5', max)])
def test_best_checkpoint_follows_select_metric(config, tmp_path, select, best):
    """best.pt — эпоха с минимумом val_loss или максимумом метрики; в чекпойнте лежит и val_loss."""
    spec, cfg = config(select)
    fit(cfg, spec.build)
    run = tmp_path / cfg.output.run_name
    log = pd.read_csv(run / 'log_val.csv', comment='#')
    log = log[log.epoch != 'test']
    col = log[select].astype(float)
    ckpt = torch.load(run / 'best.pt', map_location='cpu')
    assert ckpt['metrics'][select] == pytest.approx(best(col), abs=1e-6)
    assert int(log.epoch[col == best(col)].iloc[0]) == ckpt['epoch']
    assert 'val_loss' in ckpt['metrics']
