"""
Батчевое сэмплирование: n сэмплов на пользователя одним проходом сэмплера, у COSMOS — с кэшем ключей и
значений истории (CosmosDenoiser.cached). Кэш — только ускорение: числа те же, что без него.

    pytest tests/test_sample_many.py
"""
import pytest
import torch

from models.components import ItemEmbedding
from models.cosmos import CosmosDenoiser, DreamRecCosmos, HistoryContext, last_context, sample_context
from models.dreamrec import DreamRec

N_ITEMS, B, L, D, H, M = 50, 4, 6, 16, 4, 7


def _mask() -> torch.Tensor:
    """Разная длина истории (padding слева), один пользователь — с единственным товаром."""
    mask = torch.zeros(B, L)
    for b, n in enumerate((6, 3, 1, 4)):
        mask[b, L - n:] = 1.0
    return mask


def _denoiser() -> CosmosDenoiser:
    torch.manual_seed(0)
    den = CosmosDenoiser(D, H, n_blocks=2, max_seq_len=L, mlp_mult=2, dropout=0.0).eval()
    with torch.no_grad():                       # ненулевые сдвиги по расстоянию — иначе их кэш не проверяется
        for block in den.blocks:
            block.attn.rel_bias.normal_()
    return den


def _repeated(ctx: HistoryContext, n: int) -> HistoryContext:
    """То же условие без кэша и broadcast'а: каждая строка цели — отдельный «пользователь» с копией истории."""
    return HistoryContext(ctx.seq.repeat_interleave(n, 0), torch.ones(B * n, 1, dtype=torch.bool),
                          ctx.attn_mask.repeat_interleave(n, 0), ctx.distance)


def test_cached_denoiser_matches_plain():
    """Один вызов денойзера: кэш и общий шаг дают то же, что n копий истории без кэша."""
    den, mask = _denoiser(), _mask()
    ctx = last_context(torch.randn(B, L, D), mask)
    x = torch.randn(B * M, D)
    tau = torch.full((B * M,), 0.37)
    with torch.no_grad():
        fast = den(x, den.cached(sample_context(ctx, M)), tau)
        plain = den(x, _repeated(ctx, M), tau)
        no_cache = den(x, sample_context(ctx, M), tau)         # broadcast по запросам без кэша
    assert torch.allclose(fast, plain, atol=1e-5)
    assert torch.allclose(no_cache, plain, atol=1e-5)


def test_cached_denoiser_per_row_tau():
    """Разный шаг у строк — эмбеддинг времени считается по строкам, кэш истории не мешает."""
    den, mask = _denoiser(), _mask()
    ctx = last_context(torch.randn(B, L, D), mask)
    x, tau = torch.randn(B * M, D), torch.rand(B * M)
    with torch.no_grad():
        assert torch.allclose(den(x, den.cached(sample_context(ctx, M)), tau), den(x, _repeated(ctx, M), tau),
                              atol=1e-5)


def test_cached_chain_matches_plain():
    """Вся цепочка DDPM при одном сиде: тот же шум в том же порядке — те же сэмплы."""
    torch.manual_seed(0)
    model = DreamRecCosmos(items=ItemEmbedding.learned(N_ITEMS, D, N_ITEMS), n_heads=2, n_layers=1, d_ff=16,
                           dropout=0.0, max_seq_len=L, n_blocks=2, denoiser_heads=H, mlp_mult=2,
                           denoiser_dropout=0.0, T=30, beta_schedule='linear', retrieval_metric='dot').eval()
    mask = _mask()
    history = torch.randint(0, N_ITEMS, (B, L)).masked_fill(mask == 0, N_ITEMS)

    torch.manual_seed(5)
    fast = model.sample_many(history, mask, M, num_steps=10)                  # (M, B, D)
    torch.manual_seed(5)
    plain = model.sample(_repeated(model.encode_history(history, mask), M), num_steps=10)   # (B·M, D) по пользователям
    assert fast.shape == (M, B, D)
    assert torch.allclose(fast, plain.view(B, M, D).transpose(0, 1), atol=1e-4)
    assert not torch.allclose(fast[0], fast[1], atol=1e-3)                 # сэмплы пользователя независимы


def test_sample_context_rejects_prefix_context():
    from models.cosmos import prefix_context
    with pytest.raises(ValueError):
        sample_context(prefix_context(torch.randn(B, L, D), _mask()), M)


def test_default_sample_many_shape():
    """Модели с вектором h: тот же интерфейс (n, B, d), история кодируется один раз."""
    torch.manual_seed(0)
    model = DreamRec(n_items=N_ITEMS, padding_idx=N_ITEMS, d_emb=D, n_heads=2, d_ff=16, dropout=0.0,
                     max_seq_len=L, T=30, beta_schedule='linear', p_uncond=0.0, w_cfg=0.0,
                     retrieval_metric='dot').eval()
    mask = _mask()
    history = torch.randint(0, N_ITEMS, (B, L)).masked_fill(mask == 0, N_ITEMS)
    torch.manual_seed(5)
    out = model.sample_many(history, mask, M, num_steps=10)
    torch.manual_seed(5)
    ref = model.sample(model.encode_history(history, mask).repeat(M, 1), num_steps=10)
    assert out.shape == (M, B, D)
    assert torch.allclose(out, ref.view(M, B, D), atol=1e-6)
