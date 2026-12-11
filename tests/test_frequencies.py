"""
Ранжирование по частотам сэмплов: счётчики по вложенным префиксам и метрики с усреднением по группам равных.

    pytest tests/test_frequencies.py
"""
import itertools
import math

import pytest
import torch

from evaluate import set_metrics
from frequencies import exclude_seen, round_samples, sample_counts, tie_averaged_metrics
from models.components import ItemEmbedding
from models.cosmos import DreamRecCosmos


# --------------------------------------------------------------------------- #
# Метрики с равенствами
# --------------------------------------------------------------------------- #

def _brute_force(scores: torch.Tensor, targets: torch.Tensor, k: int) -> dict[str, float]:
    """Среднее set_metrics по всем порядкам каталога, согласованным с оценками (равные — в любом порядке)."""
    s = scores.tolist()
    rows = [perm for perm in itertools.permutations(range(len(s)))
            if all(s[perm[i]] >= s[perm[i + 1]] for i in range(len(s) - 1))]
    per = [set_metrics(torch.tensor([perm]), targets[None], k) for perm in rows]
    return {name: sum(m[name] for m in per) / len(per) for name in (f'Recall@{k}', f'NDCG@{k}')}


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('k', [1, 2, 4])
def test_ties_match_brute_force(seed, k):
    """Точное матожидание = перебор всех порядков внутри групп равных (7 товаров, счётчики 0–2)."""
    g = torch.Generator().manual_seed(seed)
    scores = torch.randint(0, 3, (7,), generator=g).float()
    targets = torch.randperm(7, generator=g)[:3]
    got = tie_averaged_metrics(scores[None], targets[None], (k,))
    want = _brute_force(scores, targets, k)
    for name, value in want.items():
        assert got[name].item() == pytest.approx(value, abs=1e-6), name


def test_no_ties_match_set_metrics():
    """Без равенств — обычная выдача по убыванию оценки."""
    g = torch.Generator().manual_seed(0)
    scores = torch.rand(8, 50, generator=g)
    targets = torch.stack([torch.randperm(50, generator=g)[:5] for _ in range(8)])
    targets[0, 3:] = -1                                              # меньше ответов у одного пользователя
    got = tie_averaged_metrics(scores, targets, (5, 20))
    ranking = scores.argsort(dim=1, descending=True)
    for k in (5, 20):
        want = set_metrics(ranking, targets, k)
        for name in (f'Recall@{k}', f'NDCG@{k}'):
            assert got[name].mean().item() == pytest.approx(want[name], abs=1e-6)


def test_all_zero_is_random_ranking():
    """Ни одного сэмпла: выдача случайна, Recall@K = K / N, NDCG@K = |F|·mean_{r≤N} g(r)·1(r≤K) / IDCG."""
    n, k, rel = 100, 20, 5
    got = tie_averaged_metrics(torch.zeros(1, n), torch.arange(rel)[None], (k,))
    dcg = rel * sum(1 / math.log2(r + 1) for r in range(1, k + 1)) / n
    idcg = sum(1 / math.log2(r + 1) for r in range(1, rel + 1))
    assert got[f'Recall@{k}'].item() == pytest.approx(k / n)
    assert got[f'NDCG@{k}'].item() == pytest.approx(dcg / idcg)


def test_no_targets_is_nan_and_seen_target_misses():
    scores = torch.tensor([[3.0, 2.0, 1.0, 0.0], [3.0, 2.0, 1.0, 0.0]])
    targets = torch.tensor([[-1, -1], [0, 1]])
    scores = exclude_seen(scores, torch.tensor([[4, 4], [4, 0]]))     # 4 — padding; у второго товар 0 в истории
    got = tie_averaged_metrics(scores, targets, (2,))
    assert torch.isnan(got['Recall@2'][0]) and torch.isnan(got['NDCG@2'][0])
    assert got['Recall@2'][1].item() == pytest.approx(0.5)            # товар 1 найден, товар 0 вне выдачи


def test_exclude_seen_keeps_zero_group():
    """Товары истории уходят ниже группы нулей и не сдвигают её позиции."""
    scores = exclude_seen(torch.tensor([[2.0, 0.0, 0.0, 0.0, 0.0]]), torch.tensor([[1, 5]]))
    assert scores[0, 1] == float('-inf') and scores[0, 0] == 2.0
    got = tie_averaged_metrics(scores, torch.tensor([[2]]), (2,))
    assert got['Recall@2'].item() == pytest.approx(1 / 3)            # группа нулей — товары 2, 3, 4 на местах 2–4


# --------------------------------------------------------------------------- #
# Счётчики
# --------------------------------------------------------------------------- #

class _Stub:
    """Сэмплы — сами товары по заранее заданной последовательности; не зависит от размера порций."""

    retrieval_metric = 'dot'

    def __init__(self, seq: torch.Tensor):
        self.items = type('Items', (), {'table': torch.eye(seq.max().item() + 1) * 8.0})()
        self.seq, self.pos = seq, 0                                     # seq: (total, B) индексы товаров

    def sample_many(self, history, mask, n, num_steps, w_cfg=None):
        out = self.items.table[self.seq[self.pos:self.pos + n]]        # (n, B, d)
        self.pos += n
        return out


def test_counts_are_nested_prefixes():
    g = torch.Generator().manual_seed(0)
    seq = torch.randint(0, 6, (100, 3), generator=g)
    history, mask = torch.zeros(3, 2, dtype=torch.long), torch.ones(3, 2)
    for per_call in (1, 7, 100):
        counts = sample_counts(_Stub(seq), history, mask, grid=(100, 10, 30), num_steps=None, samples_per_call=per_call)
        assert sorted(counts) == [10, 30, 100]
        for m, c in counts.items():
            want = torch.zeros(3, 6, dtype=torch.int32)
            want.scatter_add_(1, seq[:m].T, torch.ones(3, m, dtype=torch.int32))
            assert torch.equal(c, want), (per_call, m)


def test_counts_by_metric_share_samples():
    """dot и l2 округляют одни и те же сэмплы: при равных нормах товаров счётчики совпадают, при разных — нет."""
    from frequencies import sample_counts_by_metric
    g = torch.Generator().manual_seed(0)
    seq = torch.randint(0, 6, (40, 3), generator=g)
    history, mask = torch.zeros(3, 2, dtype=torch.long), torch.ones(3, 2)
    stub = _Stub(seq)
    out = sample_counts_by_metric(stub, history, mask, (10, 40), None, 7, ('dot', 'l2'))
    assert torch.equal(out['dot'][40], out['l2'][40])                    # сэмплы — сами товары, нормы равны

    stub = _Stub(seq)
    stub.items.table = torch.tensor([[1.0, 0.0], [3.0, 0.0]])            # разные нормы: dot тянет к длинному
    stub.sample_many = lambda h, m, n, s, w=None: torch.tensor([[[1.1, 0.0]] * 3] * n)
    out = sample_counts_by_metric(stub, history, mask, (5,), None, 5, ('dot', 'l2'))
    assert (out['dot'][5][:, 1] == 5).all() and (out['l2'][5][:, 0] == 5).all()


def test_round_samples_chunks():
    g = torch.Generator().manual_seed(0)
    items, samples = torch.randn(40, 8, generator=g), torch.randn(5, 3, 8, generator=g)
    want = (samples @ items.T).argmax(-1)
    assert torch.equal(round_samples(samples, items, 'dot', max_scores=40 * 4), want)   # кусками по 4 сэмпла


def test_counts_real_model_reproducible():
    torch.manual_seed(0)
    n_items, L = 30, 5
    model = DreamRecCosmos(items=ItemEmbedding.learned(n_items, 8, n_items), n_heads=2, n_layers=1, d_ff=16,
                           dropout=0.0, max_seq_len=L, n_blocks=2, denoiser_heads=2, mlp_mult=1, denoiser_dropout=0.0,
                           T=20, beta_schedule='linear', retrieval_metric='dot').eval()
    history, mask = torch.randint(0, n_items, (4, L)), torch.ones(4, L)
    runs = []
    for _ in range(2):
        torch.manual_seed(3)
        runs.append(sample_counts(model, history, mask, grid=(5, 50), num_steps=5, samples_per_call=16))
    assert torch.equal(runs[0][50], runs[1][50])
    assert (runs[0][5].sum(1) == 5).all() and (runs[0][50].sum(1) == 50).all()
    assert (runs[0][50] >= runs[0][5]).all()
