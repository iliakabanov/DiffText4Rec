"""
DreamRecCosmos — DreamRec с денойзером по мотивам COSMOS (Meshchaninov et al., 2025).

От DreamRec отличается только денойзер: история попадает в него не одним вектором h в concat,
а токенами энкодера, к которым токен цели обращается через cross-attention:

    x = x + time_i(emb_t)
    x = x + cross_attn(q=RMSNorm(x), k=ctx, v=ctx)
    x = x + SwiGLU(RMSNorm(x))

Self-attention нет (токен цели один, внимание к самому себе вырождается в линейный слой),
глобального h нет, CFG нет. Выход последнего блока — x̂_0.

Эмбеддинги товаров задаёт builders (model.items.source в yaml): обучаемые, текстовые или таблица
обученного SASRec. Энкодер истории, процесс DDPM и лоссы — те же, что у DreamRec.

Совместима с evaluate() через recommend(history, mask, top_k, num_steps, w_cfg).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.components import TIME_STEPS, HistoryEncoder, ItemEmbedding, sinusoidal_embedding
from models.dreamrec import GenerativeRecommender
from models.processes import DDPM


# --------------------------------------------------------------------------- #
# Условие денойзера
# --------------------------------------------------------------------------- #

class HistoryContext(NamedTuple):
    """
    История как условие. Q — запросов на пользователя: L при обучении на префиксах, иначе 1.

    Строки цели идут плоско (N, d), N = rows.sum(); в сетку (B, Q, d) они раскладываются только на
    время внимания. Процессу (DDPM) всё равно: он работает с плоскими строками и условие не читает.
    """
    seq:       torch.Tensor   # (B, L, d)     выход HistoryEncoder.encode()
    rows:      torch.Tensor   # (B, Q) bool   какие запросы реальные
    attn_mask: torch.Tensor   # (B, 1, Q, L)  float, -inf — запрещено; Q = 1 расходится broadcast'ом по запросам
    distance:  torch.Tensor   # (Q, L)        p − j: сколько шагов от ключа j до запроса на позиции p
    kv:        tuple | None = None   # на блок денойзера (k, v, сдвиг логитов) — кэш на сэмплинге, см. CosmosDenoiser.cached


def _float_mask(blocked: torch.Tensor) -> torch.Tensor:
    """(B, Q, L) bool → (B, 1, Q, L) float: прибавляется к логитам внимания."""
    return torch.zeros_like(blocked, dtype=torch.float32).masked_fill(blocked, float('-inf'))[:, None]


def prefix_context(seq: torch.Tensor, mask: torch.FloatTensor) -> HistoryContext:
    """
    Обучение на префиксах: каждая реальная позиция p — запрос, видит не-padding ключи j ≤ p.
    Диагональ разрешена всегда: у запроса на padding-позиции иначе запрещены все ключи и softmax
    даёт NaN (эти запросы не читают, см. causal_attn_mask). Энкодер каузальный, поэтому ключи j ≤ p
    не содержат будущих товаров.
    """
    L, device = seq.shape[1], seq.device
    positions = torch.arange(L, device=device)
    causal    = torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)
    blocked   = causal[None] | (mask == 0)[:, None, :]
    blocked   = blocked & ~torch.eye(L, dtype=torch.bool, device=device)
    distance  = (positions[:, None] - positions[None, :]).clamp(min=0)
    return HistoryContext(seq, mask > 0, _float_mask(blocked), distance)


def last_context(seq: torch.Tensor, mask: torch.FloatTensor) -> HistoryContext:
    """Один запрос на пользователя с последней позиции (padding слева: последний товар всегда там)."""
    B, L, device = seq.shape[0], seq.shape[1], seq.device
    rows = torch.ones(B, 1, dtype=torch.bool, device=device)
    distance = (L - 1 - torch.arange(L, device=device))[None]
    return HistoryContext(seq, rows, _float_mask((mask == 0)[:, None, :]), distance)


def sample_context(ctx: HistoryContext, n_samples: int) -> HistoryContext:
    """
    Условие last_context на n_samples запросов на пользователя: сэмплы одного пользователя — запросы к одной
    и той же истории. Строки цели идут по пользователям: строки b·n … b·n + n − 1 — сэмплы пользователя b.
    Токены истории не копируются: маска (B, 1, 1, L) и сдвиги расходятся broadcast'ом по запросам.
    """
    if ctx.rows.shape[1] != 1:
        raise ValueError(f'sample_context ждёт условие last_context (один запрос), получено Q={ctx.rows.shape[1]}')
    if n_samples < 1:
        raise ValueError(f'n_samples должен быть ≥ 1, получено {n_samples}')
    rows = torch.ones(ctx.rows.shape[0], n_samples, dtype=torch.bool, device=ctx.rows.device)
    return ctx._replace(rows=rows)


# --------------------------------------------------------------------------- #
# Денойзер
# --------------------------------------------------------------------------- #

class RMSNorm(nn.Module):
    """x / √mean(x²) · γ: убирает масштаб вектора, γ — обучаемый вес на координату. Среднее не вычитает."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.scale = d ** -0.5
        self.eps   = eps
        self.gamma = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / (x.norm(dim=-1, keepdim=True) * self.scale).clamp(min=self.eps) * self.gamma


class HistoryAttention(nn.Module):
    """
    Cross-attention токенов цели к токенам истории.

    rel_bias — обучаемый сдвиг логитов по расстоянию до ключа, своя кривая на голову. Позиционные
    эмбеддинги энкодера абсолютные: по ним запрос на позиции p не знает, какой ключ для него самый
    свежий, а на инференсе p всегда последняя.
    """

    def __init__(self, d: int, n_heads: int, max_seq_len: int, dropout: float):
        super().__init__()
        if d % n_heads != 0:
            raise ValueError(f'd={d} должно делиться на denoiser_heads={n_heads}')
        self.n_heads = n_heads
        self.dropout = dropout
        self.query = nn.Linear(d, d, bias=False)
        self.key   = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.out   = nn.Linear(d, d, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, max_seq_len))

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        """(B, T, d) → (B, n_heads, T, d / n_heads)"""
        return t.view(t.shape[0], t.shape[1], self.n_heads, -1).transpose(1, 2)

    def project(self, ctx: HistoryContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Всё, что зависит только от истории: ключи и значения (B, h, L, d/h), сдвиг логитов (B, h, Q или 1, L)."""
        k = self._split_heads(self.key(ctx.seq))
        v = self._split_heads(self.value(ctx.seq))
        return k, v, ctx.attn_mask + self.rel_bias[:, ctx.distance]

    def forward(self, x: torch.Tensor, ctx: HistoryContext,
                cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        """x (N, d) → (N, d). cache — project(ctx), посчитанный заранее; None — считается здесь."""
        B, Q = ctx.rows.shape
        k, v, bias = cache if cache is not None else self.project(ctx)
        grid = x.new_zeros(B, Q, x.shape[-1])
        grid[ctx.rows] = x
        q = self._split_heads(self.query(grid))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, Q, x.shape[-1])[ctx.rows])


class SwiGLU(nn.Module):
    """Gated MLP: down(silu(gate(x)) · up(x))."""

    def __init__(self, d: int, mult: int):
        super().__init__()
        self.gate = nn.Linear(d, d * mult, bias=False)
        self.up   = nn.Linear(d, d * mult, bias=False)
        self.down = nn.Linear(d * mult, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class DenoiserBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, max_seq_len: int, mlp_mult: int, dropout: float):
        super().__init__()
        self.time  = nn.Sequential(nn.SiLU(), nn.Linear(d, d))
        self.norm1 = RMSNorm(d)
        self.attn  = HistoryAttention(d, n_heads, max_seq_len, dropout)
        self.norm2 = RMSNorm(d)
        self.mlp   = SwiGLU(d, mlp_mult)

    def forward(self, x: torch.Tensor, ctx: HistoryContext, emb_t: torch.Tensor,
                cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        x = x + self.time(emb_t)                    # emb_t (N, d) или (1, d) — один шаг на все строки
        x = x + self.attn(self.norm1(x), ctx, cache)
        x = x + self.mlp(self.norm2(x))
        return x


class CosmosDenoiser(nn.Module):
    """
    Сеть f(x, ctx, τ): (N, d) → (N, d), предсказывает x_0. Интерфейс для процессов — как у ConcatDenoiser.
    Блоков нужно не меньше двух: в первом запрос состоит только из x_t и времени.
    """

    def __init__(self, d: int, n_heads: int, n_blocks: int, max_seq_len: int, mlp_mult: int, dropout: float):
        super().__init__()
        if n_blocks < 2:
            raise ValueError(f'n_blocks должно быть ≥ 2, иначе запрос ни разу не учтёт историю; получено {n_blocks}')
        self.d = d
        self.n_heads  = n_heads
        self.mlp_mult = mlp_mult
        self.dropout  = dropout
        self.time_mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.blocks = nn.ModuleList([DenoiserBlock(d, n_heads, max_seq_len, mlp_mult, dropout)
                                     for _ in range(n_blocks)])
        # None — выход как есть; число — x̂_0 проецируется на сферу этого радиуса. Нужно при косинусном ce:
        # лосс не задаёт норму x̂_0, а DDPM-цепочка от неё зависит (см. DreamRecCosmos)
        self.out_radius: float | None = None
        # То же, но только при сэмплинге (guided): при ce с dot норма x̂_0 в лоссе свободна — это уверенность
        # модели, а в цепочку идёт одно направление на сфере радиуса товаров
        self.sample_radius: float | None = None

    def time_embedding(self, tau: torch.Tensor) -> torch.Tensor:
        """τ (N,) ∈ [0, 1] → (N, d): sinusoidal от целого шага round(τ · TIME_STEPS) + MLP."""
        return self.time_mlp(sinusoidal_embedding(torch.round(tau * TIME_STEPS), self.d))

    def cached(self, ctx: HistoryContext) -> HistoryContext:
        """
        Условие с посчитанными заранее ключами, значениями и сдвигами логитов каждого блока. Они зависят только
        от истории, поэтому на сэмплинге их не нужно пересчитывать на каждом шаге и для каждого сэмпла.
        """
        return ctx._replace(kv=tuple(block.attn.project(ctx) for block in self.blocks))

    def forward(self, x: torch.Tensor, ctx: HistoryContext, tau: torch.Tensor) -> torch.Tensor:
        if ctx.kv is not None and bool((tau == tau[0]).all()):
            tau = tau[:1]       # сэмплинг: шаг общий у всех строк — эмбеддинг времени один, расходится broadcast'ом
        emb_t = self.time_embedding(tau)
        for i, block in enumerate(self.blocks):
            x = block(x, ctx, emb_t, None if ctx.kv is None else ctx.kv[i])
        if self.out_radius is not None:
            x = F.normalize(x, dim=-1) * self.out_radius
        return x

    def guided(self, x: torch.Tensor, ctx: HistoryContext, tau: torch.Tensor, w: float) -> torch.Tensor:
        if w != 0.0:
            raise ValueError(f'В CosmosDenoiser нет CFG: w_cfg должен быть 0, получено {w}')
        x0 = self(x, ctx, tau)
        if self.sample_radius is not None:
            x0 = F.normalize(x0, dim=-1) * self.sample_radius
        return x0

    def noise_like(self, ctx: HistoryContext) -> torch.Tensor:
        """Стартовый шум сэмплинга: (N, d), по строке на реальный запрос."""
        return torch.randn(int(ctx.rows.sum()), self.d, device=ctx.seq.device)


# --------------------------------------------------------------------------- #
# Модель
# --------------------------------------------------------------------------- #

class DreamRecCosmos(GenerativeRecommender):
    """DreamRec с CosmosDenoiser. Эмбеддинги товаров приходят готовым модулем, процесс — DDPM."""

    def __init__(self, *, items: ItemEmbedding, n_heads: int, n_layers: int, d_ff: int, dropout: float,
                 max_seq_len: int, n_blocks: int, denoiser_heads: int, mlp_mult: int, denoiser_dropout: float,
                 T: int, beta_schedule: str, retrieval_metric: str, train_prefixes: bool = False, **loss_kwargs):
        super().__init__(
            items=items,
            encoder=HistoryEncoder(items.d_emb, n_heads, d_ff, dropout, max_seq_len, n_layers),
            denoiser=CosmosDenoiser(items.d_emb, denoiser_heads, n_blocks, max_seq_len, mlp_mult, denoiser_dropout),
            process=DDPM(T, beta_schedule),
            p_uncond=0.0, w_cfg=0.0, retrieval_metric=retrieval_metric,
            train_prefixes=train_prefixes, **loss_kwargs,
        )
        if self.loss == 'ce':
            radius = float(items.table.detach().norm(dim=-1).mean())
            if self.loss_metric == 'cosine':
                # косинусный ce учит только направление x̂_0; длина — средняя норма товаров, как у x_0 в DDPM
                self.denoiser.out_radius = radius
            else:
                # ce с dot: длина x̂_0 — острота softmax, её модель выбирает сама; в цепочку — только направление
                self.denoiser.sample_radius = radius

    def encode_history(self, history: torch.LongTensor, mask: torch.FloatTensor) -> HistoryContext:
        """(B, L) индексы товаров, (B, L) маска → условие с одним запросом на пользователя."""
        return last_context(self.encoder.encode(self.items(history), mask), mask)

    @torch.no_grad()
    def sample_many(self, history: torch.LongTensor, mask: torch.FloatTensor, n_samples: int,
                    num_steps: int | None = None, w_cfg: float | None = None) -> torch.Tensor:
        """
        Как GenerativeRecommender.sample_many, но сэмплы пользователя — запросы к одной истории (sample_context),
        а ключи и значения истории считаются один раз на всю цепочку (CosmosDenoiser.cached). (n_samples, B, d).
        """
        ctx = self.denoiser.cached(sample_context(self.encode_history(history, mask), n_samples))
        x = self.sample(ctx, num_steps, w_cfg)                          # (B · n_samples, d), по пользователям
        return x.view(history.shape[0], n_samples, -1).transpose(0, 1)

    def compute_loss(self, history: torch.LongTensor, target: torch.LongTensor,
                     mask: torch.FloatTensor) -> torch.Tensor:
        """Как в GenerativeRecommender, только условие — токены истории, а не вектор h."""
        if not self.train_prefixes:
            return self._loss(self.encode_history(history, mask), target)
        seq = self.encoder.encode(self.items(history), mask)
        return self._loss(prefix_context(seq, mask), self._prefix_labels(history, target, mask))

    def config(self) -> dict:
        return {
            **super().config(),
            'n_blocks': len(self.denoiser.blocks),
            'denoiser_heads': self.denoiser.n_heads,
            'mlp_mult': self.denoiser.mlp_mult,
            'denoiser_dropout': self.denoiser.dropout,
            **({'out_radius': self.denoiser.out_radius} if self.denoiser.out_radius is not None else {}),
            **({'sample_radius': self.denoiser.sample_radius} if self.denoiser.sample_radius is not None else {}),
        }


# --------------------------------------------------------------------------- #
# Quick sanity check:  cd src && python -m models.cosmos
# --------------------------------------------------------------------------- #

if __name__ == '__main__':
    import os
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

    from models.dreamrec import RETRIEVAL_METRICS

    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    N_ITEMS, B, L, D, H = 100, 4, 8, 32, 4

    mask = torch.zeros(B, L, device=device)
    for b, n in enumerate((8, 5, 1, 3)):
        mask[b, L - n:] = 1.0
    N = int(mask.sum())

    # Денойзер отдельно: условие строится по произвольным токенам истории
    denoiser = CosmosDenoiser(D, H, 2, L, mlp_mult=1, dropout=0.0).to(device).eval()
    seq = torch.randn(B, L, D, device=device)
    x, tau = torch.randn(N, D, device=device), torch.rand(N, device=device)
    ctx = prefix_context(seq, mask)
    with torch.no_grad():
        out = denoiser(x, ctx, tau)
        assert out.shape == (N, D) and torch.isfinite(out).all()

        # Каузальность: ключи правее запроса на него не влияют, а ключи не правее — влияют
        b, p = 0, 3
        row = p                               # у первого пользователя нет паддинга: строка = позиция
        changed = seq.clone()
        changed[b, p + 1:] += 10.0
        out2 = denoiser(x, prefix_context(changed, mask), tau)
        assert torch.allclose(out[row], out2[row], atol=1e-4)
        assert not torch.allclose(out[row + 1], out2[row + 1], atol=1e-2)

        # Значения на паддинге не влияют на реальные строки
        changed = seq.clone()
        changed[mask == 0] = 100.0
        assert torch.allclose(out, denoiser(x, prefix_context(changed, mask), tau), atol=1e-4)

        # Инференс — то же, что последняя строка каждого пользователя при обучении
        ends = mask.sum(1).cumsum(0).long() - 1
        out_last = denoiser(x[ends], last_context(seq, mask), tau[ends])
        assert torch.allclose(out[ends], out_last, atol=1e-4)

        # Выход зависит от x_t
        other = denoiser(torch.randn_like(x[ends]), last_context(seq, mask), tau[ends])
        assert not torch.allclose(out_last, other, atol=1e-2)
    print('денойзер: формы, каузальность, паддинг, инференс = обучение  OK')

    # Модель целиком
    history = torch.full((B, L), N_ITEMS, dtype=torch.long, device=device)
    history[mask > 0] = torch.randint(0, N_ITEMS, (N,), device=device)
    target = torch.randint(0, N_ITEMS, (B,), device=device)

    def build(**kwargs) -> DreamRecCosmos:
        return DreamRecCosmos(items=ItemEmbedding.learned(N_ITEMS, D, N_ITEMS), n_heads=2, n_layers=1, d_ff=32,
                              dropout=0.1, max_seq_len=L, n_blocks=2, denoiser_heads=H, mlp_mult=1,
                              denoiser_dropout=0.0, T=50, beta_schedule='linear', retrieval_metric='cosine',
                              **kwargs).to(device)

    for train_prefixes in (True, False):
        model = build(train_prefixes=train_prefixes).train()
        loss = model.compute_loss(history, target, mask)
        loss.backward()
        assert torch.isfinite(loss)
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert model.items.embedding.weight.grad[N_ITEMS].abs().max() == 0.0
        assert model.denoiser.blocks[0].attn.rel_bias.grad.abs().max() > 0.0

        model.eval()
        for metric in RETRIEVAL_METRICS:
            model.retrieval_metric = metric
            recs = model.recommend(history, mask, top_k=5, num_steps=7, w_cfg=0.0)
            assert recs.shape == (B, 5) and (recs < N_ITEMS).all()
        print(f'модель, train_prefixes={train_prefixes}: loss {loss.item():.4f}, градиенты конечны, recommend  OK')

    # infonce: тот же путь через predict_clean
    model = build(train_prefixes=True, loss='infonce').train()
    loss = model.compute_loss(history, target, mask)
    loss.backward()
    assert torch.isfinite(loss) and model.denoiser.blocks[1].mlp.down.weight.grad is not None
    print(f'infonce: loss {loss.item():.4f}  OK')

    # ce: full softmax по таблице, маска товаров train, x̂_0 на сфере средней нормы товаров
    loss_items = torch.zeros(N_ITEMS, dtype=torch.bool, device=device)     # как в train: цели всегда в маске
    loss_items[history[mask > 0]] = True
    loss_items[target] = True
    assert (~loss_items).any()
    model = build(train_prefixes=True, loss='ce', loss_metric='cosine', temperature=0.05,
                  loss_items=loss_items).train()
    loss = model.compute_loss(history, target, mask)
    loss.backward()
    assert torch.isfinite(loss) and model.denoiser.blocks[1].mlp.down.weight.grad is not None
    r = model.denoiser.out_radius
    assert r is not None and abs(r - model.items.table.norm(dim=-1).mean().item()) < 1e-4
    with torch.no_grad():
        x0 = model.denoiser(torch.randn(B, D, device=device), last_context(torch.randn(B, L, D, device=device), mask),
                            torch.rand(B, device=device))
    assert torch.allclose(x0.norm(dim=-1), torch.full((B,), r, device=device), rtol=1e-4)
    logits = model._ce_logits(x0)
    assert torch.isinf(logits[:, ~loss_items]).all() and torch.isfinite(logits[:, loss_items]).all()
    model.eval()
    assert torch.isfinite(model._ce_logits(x0)).all()                  # маска только на обучении
    recs = model.recommend(history, mask, top_k=5, num_steps=7, w_cfg=0.0)
    assert recs.shape == (B, 5)
    print(f'ce: loss {loss.item():.4f}, маска товаров, |x̂_0| = {r:.3f}, recommend  OK')

    # ce с dot: на обучении норма x̂_0 свободна, на сэмплинге (guided) — сфера средней нормы товаров
    model = build(train_prefixes=True, loss='ce', loss_metric='dot', temperature=0.25, loss_items=loss_items).train()
    loss = model.compute_loss(history, target, mask)
    loss.backward()
    assert torch.isfinite(loss) and model.denoiser.out_radius is None
    r = model.denoiser.sample_radius
    assert r is not None and abs(r - model.items.table.norm(dim=-1).mean().item()) < 1e-4
    with torch.no_grad():
        ctx_t, x_t, tau_t = last_context(torch.randn(B, L, D, device=device), mask), torch.randn(B, D, device=device), \
            torch.rand(B, device=device)
        free, guided = model.denoiser(x_t, ctx_t, tau_t), model.denoiser.guided(x_t, ctx_t, tau_t, 0.0)
    assert not torch.allclose(free.norm(dim=-1), torch.full((B,), r, device=device), rtol=1e-2)
    assert torch.allclose(guided.norm(dim=-1), torch.full((B,), r, device=device), rtol=1e-4)
    assert torch.allclose(F.normalize(free, dim=-1), F.normalize(guided, dim=-1), atol=1e-5)
    model.eval()
    assert model.recommend(history, mask, top_k=5, num_steps=7, w_cfg=0.0).shape == (B, 5)
    print(f'ce dot: loss {loss.item():.4f}, норма x̂_0 свободна, на сэмплинге |x̂_0| = {r:.3f}  OK')
    try:
        build(loss='mse', loss_items=loss_items)
        raise AssertionError('loss_items без ce должен падать')
    except ValueError:
        pass

    # Autocast, как в train.py
    if device == 'cuda':
        model = build(train_prefixes=True).train()
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss = model.compute_loss(history, target, mask)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        print('autocast bfloat16  OK')

    # Защита от неверных настроек
    for bad in (dict(n_blocks=1), dict(denoiser_heads=5)):
        try:
            DreamRecCosmos(items=ItemEmbedding.learned(N_ITEMS, D, N_ITEMS), n_heads=2, n_layers=1, d_ff=32, dropout=0.1,
                           max_seq_len=L, mlp_mult=1, denoiser_dropout=0.0, T=50, beta_schedule='linear',
                           retrieval_metric='cosine', **{'n_blocks': 2, 'denoiser_heads': H, **bad})
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    print('проверка настроек  OK')

    print(f'config: {build(train_prefixes=True).config()}')
    print('\nAll checks passed')
