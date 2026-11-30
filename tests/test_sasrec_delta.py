"""
SASRec на замороженной таблице + обучаемая поправка ограниченной нормы (model_type: sasrec_delta, Let It Go?).

    pytest tests/test_sasrec_delta.py
"""
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from builders import load_model_config
from train import fit

N_ITEMS, N_OLD, D_RAW, D = 60, 50, 24, 8
RATIO = 0.5


@pytest.fixture
def config(tmp_path):
    """Товары 0..N_OLD-1 есть в train, N_OLD..N_ITEMS-1 — новые."""
    rng = np.random.default_rng(0)
    with open(tmp_path / 'emb.pickle', 'wb') as f:
        pickle.dump(rng.standard_normal((N_ITEMS, D_RAW)).astype(np.float32), f)
    seqs = [[(6 * u + j) % N_OLD for j in range(6)] for u in range(32)]     # покрывают все 0..N_OLD-1
    pd.DataFrame({'seq': [s[:-1] for s in seqs], 'len_seq': [5] * 32, 'next': [s[-1] for s in seqs]}) \
        .to_pickle(tmp_path / 'train_data.df')
    pd.DataFrame({'seq': [s[:5] for s in seqs[:8]], 'len_seq': [5] * 8, 'next': [N_OLD + i for i in range(8)]}) \
        .to_pickle(tmp_path / 'val_data.df')

    def write(lr=1e-3, num_epochs=1, **model):
        cfg = {
            'seed': 0, 'model_type': 'sasrec_delta',
            'data': {'data_dir': str(tmp_path), 'padding_idx': N_ITEMS, 'n_items': N_ITEMS, 'batch_size': 8,
                     'num_workers': 0, 'max_seq_len': 6},
            'model': {'items': {'source': 'text', 'emb_path': str(tmp_path / 'emb.pickle'),
                                'preprocess': {'center': True, 'pca': D, 'scale_std': 'per_component'},
                                'whitening_cache': str(tmp_path / 'wh.npz')},
                      'n_heads': 2, 'n_layers': 1, 'd_ff': 8, 'dropout': 0.0, 'loss': 'ce', 'neg_ratio': 4,
                      'temperature': 1.0, 'retrieval_metric': 'dot', 'train_prefixes': True, 'loss_metric': 'dot',
                      'train_items_only': True, 'max_delta_ratio': RATIO, **model},
            'optimizer': {'name': 'adam', 'lr': lr, 'weight_decay': 0.0, 'grad_clip': 1.0,
                          'num_epochs': num_epochs, 'warmup_epochs': 0, 'ema_decay': None},
            'eval': {'every_epochs': 1, 'top_k': [5], 'select_metric': 'NDCG@5'},
            'output': {'dir': str(tmp_path), 'run_name': 'run'},
        }
        path = tmp_path / 'cfg.yaml'
        path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
        return load_model_config(path)
    return write


def _build(config, **kwargs):
    spec, cfg = config(**kwargs)
    return spec.build(cfg)


def _batch():
    history = torch.tensor([[N_ITEMS, N_ITEMS, 1, 2, 3, 4], [5, 6, 7, 8, 9, 10]])
    return history, torch.tensor([11, 12]), (history != N_ITEMS).float()


def _ratios(items) -> torch.Tensor:
    """‖d_i‖ / ‖c_i‖ по всем товарам без padding."""
    with torch.no_grad():
        return items.delta[:N_ITEMS].norm(dim=-1) / items.content.table.norm(dim=-1)


def test_init_new_items_are_pure_content(config):
    items = _build(config).items
    assert items.d_emb == D and items.table.shape == (N_ITEMS, D)
    assert torch.equal(items.delta[N_OLD:], torch.zeros(N_ITEMS - N_OLD + 1, D))      # новые и padding
    assert (items.delta[:N_OLD].norm(dim=-1) > 0).all()
    assert torch.allclose(items.table, items.content.table + items.delta[:N_ITEMS])
    assert torch.equal(items(torch.tensor([N_ITEMS])), torch.zeros(1, D))             # padding — ноль
    assert items.info['delta_trainable_items'] == N_OLD and items.info['max_delta_ratio'] == RATIO


def test_gradient_reaches_delta_only(config):
    model = _build(config).train()
    history, target, mask = _batch()
    model.compute_loss(history, target, mask).backward()
    assert all(p.grad is None for p in model.items.content.parameters())
    grad = model.items.delta.grad
    assert grad[:N_OLD].abs().sum() > 0
    # новых товаров нет ни во входе, ни в softmax лосса (train_items_only), padding отрезан F.embedding
    assert grad[N_OLD:].abs().max() == 0


def test_post_step_projects_onto_ball(config):
    items = _build(config).items
    with torch.no_grad():
        items.delta.normal_(std=100.0)
        items.delta[:5] *= 1e-6                     # короткие строки проекция не трогает
    short = items.delta[:5].clone()
    items.post_step()
    r = _ratios(items)
    assert torch.allclose(r[5:N_OLD], torch.full((N_OLD - 5,), RATIO), atol=1e-5)
    assert torch.equal(items.delta[:5], short)
    assert torch.equal(items.delta[N_OLD:], torch.zeros(N_ITEMS - N_OLD + 1, D))


def test_fit_keeps_bound_and_content(config, tmp_path):
    """Крупный lr выталкивает d за границу; train.py после каждого шага проецирует обратно."""
    spec, cfg = config(lr=1.0, num_epochs=2)
    content = spec.build(cfg).items.content.table.clone()
    fit(cfg, spec.build)
    model = spec.build(cfg)
    model.load_state_dict(torch.load(tmp_path / 'run' / 'latest.pt', map_location='cpu')['model_state'])
    r = _ratios(model.items)
    assert r.max() <= RATIO + 1e-5
    assert r.max() > RATIO - 1e-3                    # граница действительно достигалась: проекция работала
    assert torch.equal(model.items.delta[N_OLD:], torch.zeros(N_ITEMS - N_OLD + 1, D))
    assert torch.equal(model.items.content.table, content)


# --------------------------------------------------------------------------- #
# max_delta_ratio: null — content init + дообучение всей таблицы
# --------------------------------------------------------------------------- #

def test_unbounded_starts_at_content(config):
    items = _build(config, max_delta_ratio=None).items
    assert torch.equal(items.delta, torch.zeros(N_ITEMS + 1, D))
    assert torch.equal(items.table, items.content.table)
    assert items.info['max_delta_ratio'] is None and items.info['delta_trainable_items'] == N_OLD


def test_unbounded_fit_moves_old_items_only(config, tmp_path):
    spec, cfg = config(lr=1.0, num_epochs=2, max_delta_ratio=None)
    content = spec.build(cfg).items.content.table.clone()
    fit(cfg, spec.build)
    model = spec.build(cfg)
    model.load_state_dict(torch.load(tmp_path / 'run' / 'latest.pt', map_location='cpu')['model_state'])
    assert _ratios(model.items)[:N_OLD].max() > 2 * RATIO          # границы нет: уходят дальше шара sasrec_delta
    assert torch.equal(model.items.table[N_OLD:], content[N_OLD:])  # новые товары — чистый контент
    assert torch.equal(model.items.content.table, content)


def test_delta_from_zero_equals_finetuning_table():
    """Adam по d (c заморожена, d = 0 на старте) даёт ту же таблицу, что Adam по самой таблице с init c."""
    torch.manual_seed(0)
    c = torch.randn(N_ITEMS, D)
    w, h = torch.randn(N_ITEMS, D), torch.randn(4, D)
    table = torch.nn.Parameter(c.clone())
    delta = torch.nn.Parameter(torch.zeros(N_ITEMS, D))
    opt_t, opt_d = torch.optim.Adam([table], lr=0.1), torch.optim.Adam([delta], lr=0.1)
    for _ in range(5):
        for opt, e in ((opt_t, lambda: table), (opt_d, lambda: c + delta)):
            opt.zero_grad()
            ((h @ e().T).logsumexp(-1).sum() + (e() * w).sum()).backward()
            opt.step()
    assert torch.allclose(table, c + delta, atol=1e-5)


def test_learned_source_is_rejected(config):
    with pytest.raises(ValueError, match='sasrec_delta'):
        _build(config, items={'source': 'learned', 'd_emb': D})


def test_ratio_is_required(config, tmp_path):
    spec, _ = config()
    raw = yaml.safe_load((tmp_path / 'cfg.yaml').read_text(encoding='utf-8'))
    del raw['model']['max_delta_ratio']
    (tmp_path / 'cfg.yaml').write_text(yaml.safe_dump(raw), encoding='utf-8')
    with pytest.raises(ValueError, match='max_delta_ratio'):
        load_model_config(tmp_path / 'cfg.yaml')
