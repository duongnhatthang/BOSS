import numpy as np
import pytest

from warmuth_algorithms import UncenteredOnlinePCA


@pytest.mark.parametrize('norm, expected_energy', [(0.0, 0.0), (0.5, 0.25), (2.0, 1.0)])
def test_online_pca_preserves_subunit_energy_and_clips_above_one(norm, expected_energy):
    pca = UncenteredOnlinePCA(n=3, k=2, eta=np.log(2), seed=8)
    pca.update(np.array([norm, 0.0, 0.0]), np.diag([1.0, 0.0, 0.0]))

    first_weight = 2.0 ** (-expected_energy)
    expected = np.diag([first_weight, 1.0, 1.0]) / (first_weight + 2.0)
    np.testing.assert_allclose(pca.W, expected, atol=1e-12)
