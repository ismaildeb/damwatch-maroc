"""Tests des entrées du modèle (sans torch ni réseau)."""
import numpy as np

from damwatch.models.features import CHANNELS, build_features, standardize


def test_build_features_shape_and_indices():
    refl = np.zeros((6, 4, 4), "float32")
    refl[1] = 0.08   # B03 (vert)
    refl[3] = 0.02   # B08 (PIR)
    refl[4] = 0.01   # B11 (SWIR1)
    f = build_features(refl)
    assert f.shape == (len(CHANNELS), 4, 4) and f.dtype == np.float32
    assert np.allclose(f[CHANNELS.index("MNDWI")], (0.08 - 0.01) / 0.09)
    assert np.allclose(f[CHANNELS.index("NDWI")], (0.08 - 0.02) / 0.10)


def test_build_features_handles_nan_and_zero_division():
    refl = np.full((6, 2, 2), np.nan, "float32")
    f = build_features(refl)
    assert np.isfinite(f).all() and (f == 0).all()


def test_standardize():
    x = np.ones((2, 3, 3), "float32") * np.array([2.0, 5.0])[:, None, None]
    out = standardize(x, np.array([2.0, 1.0]), np.array([1.0, 2.0]))
    assert np.allclose(out[0], 0) and np.allclose(out[1], 2)
