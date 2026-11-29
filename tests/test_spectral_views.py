"""On-the-fly spectral views (Alberts et al. 2025 `combined` augmentation) and index-based training rows."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from matformer.data_modules.base import MoleculeDataset
from matformer.utils.augmentations import SHIFT_VIEW, horizontal_shift_augment, spectral_view


def _minmax(x):
    x = np.asarray(x, dtype=np.float32)
    return (x - x.min()) / (x.max() - x.min())


def _spectrum(n=1725, seed=0):
    rng = np.random.default_rng(seed)
    return _minmax(rng.random(n))


def test_views_match_the_reference_augmentations():
    s = _spectrum()
    np.testing.assert_allclose(spectral_view(s, 1, [0.75, 1.25]), _minmax(gaussian_filter1d(s, 0.75)), atol=1e-6)
    np.testing.assert_allclose(spectral_view(s, 2, [0.75, 1.25]), _minmax(gaussian_filter1d(s, 1.25)), atol=1e-6)
    for i in (0, 1):
        np.testing.assert_allclose(spectral_view(s, SHIFT_VIEW + i, [0.75]),
                                   _minmax(horizontal_shift_augment(s, 2)[i]), atol=1e-6)


def test_views_are_normalised_and_keep_length():
    s = _spectrum()
    for v in (1, 2, SHIFT_VIEW, SHIFT_VIEW + 1):
        out = spectral_view(s, v, [0.75, 1.25])
        assert out.shape == s.shape and out.dtype == np.float32
        assert np.isclose(out.min(), 0) and np.isclose(out.max(), 1)


def test_indexed_rows_share_stored_spectra():
    stored = np.stack([_spectrum(seed=0), _spectrum(seed=1)])
    spec_index = np.array([0, 0, 0, 1], dtype=np.int32)
    views = np.array([0, 1, SHIFT_VIEW, 0], dtype=np.int16)
    smiles = torch.arange(4 * 5).reshape(4, 5)
    ds = MoleculeDataset(stored, smiles, torch.zeros(4, 3), torch.ones(4), spec_index=spec_index, views=views,
                         smooth_sigmas=[0.75, 1.25])
    assert len(ds) == 4
    np.testing.assert_array_equal(ds[0][0].numpy(), stored[0])                       # original
    np.testing.assert_allclose(ds[1][0].numpy(), spectral_view(stored[0], 1, [0.75, 1.25]))
    np.testing.assert_allclose(ds[2][0].numpy(), spectral_view(stored[0], SHIFT_VIEW, [0.75, 1.25]))
    np.testing.assert_array_equal(ds[3][0].numpy(), stored[1])
    assert torch.equal(ds[2][1], smiles[2])                                           # row-aligned targets


def test_plain_dataset_unchanged():
    stored = np.stack([_spectrum(seed=0), _spectrum(seed=1)])
    ds = MoleculeDataset(stored, torch.zeros(2, 5, dtype=torch.long), torch.zeros(2, 3), torch.ones(2))
    np.testing.assert_array_equal(ds[1][0].numpy(), stored[1])
