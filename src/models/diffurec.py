"""
DiffuRec (Li et al., TOIS 2023) — перенос из соседнего репозитория D:/Skoltech/Thesis/DiffuRec (src/diffurec.py,
src/model.py) на нашу таблицу товаров: вместо обучаемых ID-эмбеддингов — замороженная ItemEmbedding (у нас S_1024
× радиус из конфига). Всё остальное — как в оригинале:

    вход        rep = LayerNorm(dropout_emb(E[история])), без позиционных эмбеддингов (в оригинале закомментированы);
    денойзер    x_t + MLP(sinusoidal(t·1000/T)) → λ·x_t прибавляется к каждой позиции истории (λ ~ N(λ₀, λ₀)
                поэлементно, и на обучении, и на инференсе) → двунаправленный pre-norm трансформер (GELU, xavier) →
                LayerNorm(dropout(·)) последней позиции = x̂_0;
    процесс     DDPM на T шагах (по умолчанию 32, расписание trunc_lin), t на обучении равномерно (lossaware-сэмплер
                оригинала не обновляется — фактически равномерный);
    лосс        CE по каталогу: логиты = ⟨x̂_0, e_i⟩ / temperature (оригинал: ⟨x̂_0, e_i⟩ с ID-эмбеддингами);
    инференс    полная обратная цепочка из x_T ~ N(0, I) по всем T шагам (mean + exp(½·log σ²)·шум, на t = 0 без
                шума; log σ² = log(append(posterior_variance[1], betas[1:])) — как в оригинале), выдача — top-K
                по ⟨x_0, e_i⟩. Режимы sampling_mode: original | one_step_zero | no_noise (как reverse_p_sample).

Отличия от оригинала:
    — таблица товаров замороженная (текст), её радиус задаётся предобработкой; temperature вместо голого dot;
    — маска внимания закрывает padding-ключи (в оригинале маскировались только строки-запросы, и реальные позиции
      смотрели на padding);
    — префиксы: в оригинале каждый префикс истории — отдельный пример (внимание двунаправленное, общий проход по
      префиксам невозможен). Здесь на строку берётся prefix_samples случайных префиксов, вес префикса — n_валидных
      / prefix_samples, лосс — взвешенное среднее: несмещённая (как отношение) оценка среднего по всем префиксам
      батча;
    — num_steps из evaluate() игнорируется: цепочка всегда по всем T шагам, как в оригинале.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.components import ItemEmbedding, sinusoidal_embedding

SAMPLING_MODES = ('original', 'one_step_zero', 'no_noise')


# --------------------------------------------------------------------------- #
# Расписание шума (get_named_beta_schedule оригинала)
# --------------------------------------------------------------------------- #

def _betas_for_alpha_bar(T: int, alpha_bar, max_beta: float = 0.999) -> np.ndarray:
    return np.array([min(1 - alpha_bar((i + 1) / T) / alpha_bar(i / T), max_beta) for i in range(T)])


def _betas_for_alpha_bar_left(T: int, alpha_bar, max_beta: float = 0.999) -> np.ndarray:
    betas = [min(1 - alpha_bar(0), max_beta)]
    betas += [min(1 - alpha_bar((i + 1) / T) / alpha_bar(i / T), max_beta) for i in range(T - 1)]
    return np.array(betas)


def named_betas(name: str, T: int) -> np.ndarray:
    scale = 1000 / T
    if name == 'linear':
        return np.linspace(scale * 1e-4, scale * 0.02, T, dtype=np.float64)
    if name == 'cosine':
        return _betas_for_alpha_bar(T, lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2)
    if name == 'sqrt':
        return _betas_for_alpha_bar(T, lambda t: 1 - np.sqrt(t + 0.0001))
    if name == 'trunc_cos':
        return _betas_for_alpha_bar_left(T, lambda t: np.cos((t + 0.1) / 1.1 * np.pi / 2) ** 2)
    if name == 'trunc_lin':
        beta_start, beta_end = scale * 1e-4 + 0.01, scale * 0.02 + 0.01
        if beta_end > 1:
            beta_end = scale * 0.001 + 0.01
        return np.linspace(beta_start, beta_end, T, dtype=np.float64)
    if name == 'pw_lin':
        first = np.linspace(scale * 1e-4 + 0.01, scale * 1e-4, 10, dtype=np.float64)
        return np.concatenate([first, np.linspace(scale * 1e-4, scale * 0.02, T - 10, dtype=np.float64)])
    raise ValueError(f'неизвестное расписание {name!r}: linear, cosine, sqrt, trunc_cos, trunc_lin, pw_lin')


# --------------------------------------------------------------------------- #
# Трансформер оригинала (pre-norm, GELU tanh, xavier)
# --------------------------------------------------------------------------- #

class _FFN(nn.Module):
    def __init__(self, d: int, dropout: float, ff_mult: int):
        super().__init__()
        self.w_1, self.w_2 = nn.Linear(d, d * ff_mult), nn.Linear(d * ff_mult, d)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_normal_(self.w_1.weight)
        nn.init.xavier_normal_(self.w_2.weight)

    def forward(self, x):
        return self.w_2(self.dropout(F.gelu(self.w_1(x), approximate='tanh')))


class _MHA(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        if d % heads:
            raise ValueError(f'размер {d} не делится на число голов {heads}')
        self.h, self.dh = heads, d // heads
        self.qkv = nn.ModuleList([nn.Linear(d, d) for _ in range(3)])
        self.out = nn.Linear(d, d)
        nn.init.xavier_normal_(self.out.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_pad):
        B, L, _ = x.shape
        q, k, v = [lin(x).view(B, L, self.h, self.dh).transpose(1, 2) for lin in self.qkv]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        att = att.masked_fill(key_pad[:, None, None, :], -1e9)                       # padding-ключи закрыты
        att = self.dropout(torch.softmax(att, dim=-1))
        return self.out((att @ v).transpose(1, 2).reshape(B, L, -1))


class _Block(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float, ff_mult: int):
        super().__init__()
        self.att, self.ffn = _MHA(d, heads, dropout), _FFN(d, dropout, ff_mult)
        self.n1, self.n2 = nn.LayerNorm(d, eps=1e-12), nn.LayerNorm(d, eps=1e-12)
        self.d1, self.d2, self.d3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, key_pad):
        x = x + self.d1(self.att(self.n1(x), key_pad))
        x = x + self.d2(self.ffn(self.n2(x)))
        return self.d3(x)


class _XStart(nn.Module):
    """Diffu_xstart оригинала: (rep истории, x_t, t) → x̂_0."""

    def __init__(self, d: int, n_blocks: int, heads: int, dropout: float, ff_mult: int, lambda_uncertainty: float):
        super().__init__()
        self.d = d
        self.time_embed = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))
        self.blocks = nn.ModuleList([_Block(d, heads, dropout, ff_mult) for _ in range(n_blocks)])
        self.lam = lambda_uncertainty
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d, eps=1e-12)

    def forward(self, rep, x_t, t_scaled, key_pad):
        x_t = x_t + self.time_embed(sinusoidal_embedding(t_scaled, self.d))
        lam = self.lam + self.lam * torch.randn_like(rep)                            # N(λ₀, λ₀) поэлементно
        h = rep + lam * x_t[:, None, :]
        for blk in self.blocks:
            h = blk(h, key_pad)
        return self.norm(self.dropout(h))[:, -1]


# --------------------------------------------------------------------------- #
# Модель
# --------------------------------------------------------------------------- #

class DiffuRec(nn.Module):
    def __init__(self, items: ItemEmbedding, n_blocks: int, n_heads: int, ff_mult: int, dropout: float,
                 emb_dropout: float, T: int, noise_schedule: str, lambda_uncertainty: float,
                 rescale_timesteps: bool = True, temperature: float = 1.0, train_prefixes: bool = True,
                 prefix_samples: int = 4, retrieval_metric: str = 'dot', sampling_mode: str = 'original',
                 loss_items: torch.BoolTensor | None = None):
        super().__init__()
        if sampling_mode not in SAMPLING_MODES:
            raise ValueError(f'sampling_mode должен быть одним из {SAMPLING_MODES}, получено {sampling_mode!r}')
        if retrieval_metric != 'dot':
            raise ValueError('DiffuRec ранжирует по скалярному произведению: retrieval_metric = dot')
        self.items = items
        self.d = items.d_emb
        self.pad = items.n_items
        self.emb_dropout = nn.Dropout(emb_dropout)
        self.in_norm = nn.LayerNorm(self.d, eps=1e-12)
        self.xstart = _XStart(self.d, n_blocks, n_heads, dropout, ff_mult, lambda_uncertainty)
        self.T, self.noise_schedule, self.rescale = T, noise_schedule, rescale_timesteps
        self.temperature, self.train_prefixes, self.prefix_samples = temperature, train_prefixes, prefix_samples
        self.retrieval_metric, self.sampling_mode = retrieval_metric, sampling_mode
        self._arch = dict(n_blocks=n_blocks, n_heads=n_heads, ff_mult=ff_mult, dropout=dropout,
                          emb_dropout=emb_dropout, lambda_uncertainty=lambda_uncertainty)
        self.register_buffer('loss_items', loss_items, persistent=False)

        betas = named_betas(noise_schedule, T)
        ac = np.cumprod(1.0 - betas)
        ac_prev = np.append(1.0, ac[:-1])
        post_var = betas * (1.0 - ac_prev) / (1.0 - ac)
        buf = {
            'sqrt_ac': np.sqrt(ac), 'sqrt_1m_ac': np.sqrt(1.0 - ac),
            'coef1': betas * np.sqrt(ac_prev) / (1.0 - ac),
            'coef2': (1.0 - ac_prev) * np.sqrt(1.0 - betas) / (1.0 - ac),
            'log_var': np.log(np.append(post_var[1], betas[1:])),
        }
        for k, v in buf.items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32), persistent=False)

    # ---------------- части ----------------
    def _rep(self, history: torch.LongTensor) -> torch.Tensor:
        return self.in_norm(self.emb_dropout(self.items(history)))

    def _t(self, t: torch.LongTensor) -> torch.Tensor:
        return t.float() * (1000.0 / self.T) if self.rescale else t.float()

    def _x0(self, rep, x_t, t, key_pad):
        return self.xstart(rep, x_t, self._t(t), key_pad)

    def _logits(self, x0: torch.Tensor) -> torch.Tensor:
        logits = (x0 @ self.items.table.T).float() / self.temperature
        if self.training and self.loss_items is not None:
            logits = logits.masked_fill(~self.loss_items, float('-inf'))
        return logits

    # ---------------- обучение ----------------
    def _prefixes(self, history: torch.LongTensor, target: torch.LongTensor, mask: torch.FloatTensor):
        """prefix_samples случайных префиксов на строку: (история префикса (M, L), цель (M,), вес (M,))."""
        B, L = history.shape
        n_valid = (mask > 0).sum(1)                                                  # padding слева
        start = L - n_valid
        k = self.prefix_samples
        u = torch.rand(B, k, device=history.device)
        p = start[:, None] + (u * n_valid[:, None]).long()                          # позиция конца префикса
        nxt = torch.cat([history[:, 1:], target[:, None]], dim=1)                   # цель позиции i
        rows = torch.arange(B, device=history.device)[:, None].expand(B, k)
        tgt = nxt[rows, p]
        idx = p[..., None] - (L - 1) + torch.arange(L, device=history.device)        # (B, k, L)
        keep = idx >= start[:, None, None]
        h = torch.where(keep, history[rows[..., None], idx.clamp(min=0)], torch.full_like(idx, self.pad))
        w = (n_valid.float() / k)[:, None].expand(B, k)
        return h.reshape(B * k, L), tgt.reshape(-1), w.reshape(-1)

    def compute_loss(self, history: torch.LongTensor, target: torch.LongTensor,
                     mask: torch.FloatTensor) -> torch.Tensor:
        if self.train_prefixes:
            history, target, w = self._prefixes(history, target, mask)
        else:
            w = torch.ones(history.shape[0], device=history.device)
        key_pad = history == self.pad
        x0 = self.items(target)
        t = torch.randint(0, self.T, (history.shape[0],), device=history.device)
        x_t = self.sqrt_ac[t, None] * x0 + self.sqrt_1m_ac[t, None] * torch.randn_like(x0)
        x0_hat = self._x0(self._rep(history), x_t, t, key_pad)
        ce = F.cross_entropy(self._logits(x0_hat), target, reduction='none')
        return (w * ce).sum() / w.sum()

    # ---------------- инференс ----------------
    @torch.no_grad()
    def _reverse(self, history: torch.LongTensor) -> torch.Tensor:
        """reverse_p_sample оригинала: (B, L) → x_0 (B, d)."""
        key_pad = history == self.pad
        rep = self._rep(history)
        B, dev = history.shape[0], history.device
        x = torch.randn(B, self.d, device=dev)
        if self.sampling_mode == 'one_step_zero':
            return self._x0(rep, torch.zeros_like(x), torch.full((B,), self.T - 1, device=dev), key_pad)
        if self.sampling_mode == 'no_noise':
            x = torch.zeros_like(x)
        for i in reversed(range(self.T)):
            t = torch.full((B,), i, device=dev, dtype=torch.long)
            x0 = self._x0(rep, x, t, key_pad)
            x = self.coef1[i] * x0 + self.coef2[i] * x
            if i > 0 and self.sampling_mode == 'original':
                x = x + torch.exp(0.5 * self.log_var[i]) * torch.randn_like(x)
        return x

    @torch.no_grad()
    def sample_many(self, history: torch.LongTensor, mask: torch.FloatTensor, n_samples: int,
                    num_steps: int | None = None, w_cfg: float | None = None) -> torch.Tensor:
        """n_samples независимых цепочек на пользователя: (n_samples, B, d). num_steps и w_cfg не используются."""
        B = history.shape[0]
        x = self._reverse(history.repeat(n_samples, 1))
        return x.view(n_samples, B, -1)

    @torch.no_grad()
    def recommend(self, history: torch.LongTensor, mask: torch.FloatTensor, top_k: int = 20,
                  num_steps: int | None = None, w_cfg: float | None = None) -> torch.LongTensor:
        """Одна обратная цепочка → top_k по ⟨x_0, e_i⟩ (как predict_scores оригинала)."""
        return (self._reverse(history) @ self.items.table.T).topk(top_k, dim=-1).indices

    def config(self) -> dict:
        return {'model': 'DiffuRec', 'n_items': self.items.n_items, 'd_emb': self.d, **self.items.info,
                **self._arch, 'T': self.T, 'noise_schedule': self.noise_schedule,
                'rescale_timesteps': self.rescale, 'temperature': self.temperature,
                'train_prefixes': self.train_prefixes, 'prefix_samples': self.prefix_samples,
                'retrieval_metric': self.retrieval_metric, 'sampling_mode': self.sampling_mode,
                **({'loss_items': int(self.loss_items.sum())} if self.loss_items is not None else {})}


# --------------------------------------------------------------------------- #
# Тесты
# --------------------------------------------------------------------------- #

if __name__ == '__main__':
    torch.manual_seed(0)
    N, d, L, B = 50, 16, 7, 4
    items = ItemEmbedding.learned(N, d, N, frozen=True)
    m = DiffuRec(items, n_blocks=2, n_heads=4, ff_mult=4, dropout=0.0, emb_dropout=0.0, T=32,
                 noise_schedule='trunc_lin', lambda_uncertainty=0.001, temperature=math.sqrt(d), prefix_samples=3)
    hist = torch.randint(0, N, (B, L))
    hist[0, :4] = N                                                                 # padding слева у строки 0
    mask = (hist != N).float()
    tgt = torch.randint(0, N, (B,))

    # Префиксы: конец префикса — реальная позиция, цель — следующий товар, padding слева
    h, t, w = m._prefixes(hist, tgt, mask)
    nxt = torch.cat([hist[:, 1:], tgt[:, None]], 1)
    for r in range(B * 3):
        b = r // 3
        real = h[r][h[r] != N]
        p = (L - int(mask[b].sum())) + len(real) - 1
        assert torch.equal(real, hist[b, L - int(mask[b].sum()):p + 1]), 'префикс — начало истории'
        assert int(t[r]) == int(nxt[b, p]), 'цель — следующий товар'
        assert (h[r][:L - len(real)] == N).all(), 'padding слева'
    assert torch.allclose(w.view(B, 3)[:, 0], mask.sum(1) / 3)
    print('Префиксы  OK')

    loss = m.compute_loss(hist, tgt, mask)
    loss.backward()
    assert torch.isfinite(loss) and abs(loss.item() - math.log(N)) < 3
    print(f'Лосс {loss.item():.3f} (ln N = {math.log(N):.3f})  OK')

    # Padding-ключи не влияют на выход
    m.eval()
    torch.manual_seed(1)
    a = m._x0(m._rep(hist), torch.zeros(B, d), torch.full((B,), 5), hist == N)
    hist2 = hist.clone()
    hist2[0, :4] = 3                                                                 # мусор в padding строки 0
    torch.manual_seed(1)
    b = m._x0(m._rep(hist2), torch.zeros(B, d), torch.full((B,), 5), hist == N)
    assert torch.allclose(a[0], b[0], atol=1e-5)
    print('Маска padding  OK')

    # На t = 0 коэффициенты дают x = x̂_0
    assert abs(float(m.coef1[0]) - 1) < 1e-5 and abs(float(m.coef2[0])) < 1e-6
    r = m.recommend(hist, mask, top_k=5)
    s = m.sample_many(hist, mask, 3)
    assert r.shape == (B, 5) and s.shape == (3, B, d)
    print('Инференс  OK')
