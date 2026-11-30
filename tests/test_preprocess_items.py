"""
Предобработка таблицы товаров whitening.preprocess_items: центрирование, PCA и масштаб — по отдельности.

    pytest tests/test_preprocess_items.py
"""
import numpy as np
import pytest

from whitening import apply_whitening, compute_whitening, preprocess_items

N, D, K = 200, 16, 6


@pytest.fixture
def emb():
    rng = np.random.default_rng(0)
    return (rng.standard_normal((N, D)) * np.linspace(0.5, 3.0, D) + 2.0).astype(np.float32)   # сдвиг и разные std


@pytest.mark.parametrize('scale_std, per_component', [('global', False), ('per_component', True)])
def test_center_pca_scale_matches_old_whitening(emb, tmp_path, scale_std, per_component):
    """center + pca + scale_std — прежний use_pca: true с per_component_whitening."""
    old = apply_whitening(emb, *compute_whitening(emb.astype(np.float64), n_components=K,
                                                   per_component=per_component, verbose=False))
    new = preprocess_items(emb, center=True, pca=K, scale_std=scale_std, cache_base=tmp_path / 'wh.npz')
    np.testing.assert_allclose(new, old, rtol=1e-5, atol=1e-5)


def test_all_off_is_raw(emb):
    out = preprocess_items(emb, center=False, pca=None, scale_std='none', cache_base=None)
    np.testing.assert_array_equal(out, emb)


def test_center_only(emb):
    out = preprocess_items(emb, center=True, pca=None, scale_std='none', cache_base=None)
    np.testing.assert_allclose(out, emb - emb.astype(np.float64).mean(0), atol=1e-5)


def test_scale_without_center_keeps_mean_and_ignores_it_in_std(emb):
    """std — разброс вокруг среднего координаты: без центрирования среднее остаётся, но масштаб тот же."""
    pc = preprocess_items(emb, center=False, pca=None, scale_std='per_component', cache_base=None).astype(np.float64)
    np.testing.assert_allclose(pc.std(0), 1.0, atol=1e-5)
    assert np.abs(pc.mean(0)).min() > 0.5
    glob = preprocess_items(emb, center=False, pca=None, scale_std='global', cache_base=None).astype(np.float64)
    np.testing.assert_allclose(glob.var(0).mean(), 1.0, atol=1e-5)
    centered = preprocess_items(emb, center=True, pca=None, scale_std='global', cache_base=None)
    np.testing.assert_allclose(glob - glob.mean(0), centered, atol=1e-4)


def test_pca_without_center_is_shifted_projection(emb, tmp_path):
    """Без центрирования проекция на тот же базис отличается от центрированной только сдвигом."""
    kw = dict(pca=K, scale_std='none', cache_base=tmp_path / 'wh.npz')
    centered, raw = preprocess_items(emb, center=True, **kw), preprocess_items(emb, center=False, **kw)
    assert raw.shape == (N, K)
    np.testing.assert_allclose(raw - raw.mean(0), centered, atol=1e-4)
    assert np.abs(raw.mean(0)).max() > 0.1


def test_one_cache_file_for_all_scales(emb, tmp_path):
    """Базис PCA не зависит от scale_std: все варианты читают один файл <base>_k<pca>_pc.npz."""
    for scale_std in ('global', 'per_component', 'none'):
        preprocess_items(emb, center=True, pca=K, scale_std=scale_std, cache_base=tmp_path / 'wh.npz')
    assert sorted(p.name for p in tmp_path.iterdir()) == [f'wh_k{K}_pc.npz']


@pytest.mark.parametrize('kwargs, match', [
    (dict(center=True, pca=None, scale_std='pc'), 'scale_std'),
    (dict(center=True, pca=D + 1, scale_std='none'), 'pca'),
    (dict(center=True, pca=0, scale_std='none'), 'pca'),
])
def test_invalid(emb, tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        preprocess_items(emb, cache_base=tmp_path / 'wh.npz', **kwargs)


def test_pca_needs_cache(emb):
    with pytest.raises(ValueError, match='whitening_cache'):
        preprocess_items(emb, center=True, pca=K, scale_std='none', cache_base=None)
