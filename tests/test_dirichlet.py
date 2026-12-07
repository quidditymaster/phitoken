import numpy as np
import pytest

import phitoken as phit


def monte_carlo_kl(alpha, beta, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(alpha, n)
    q = rng.dirichlet(beta, n)
    return np.mean(np.sum(p*(np.log(p) - np.log(q)), axis=1))


@pytest.mark.parametrize("alpha,beta", [
    ([2.0, 1.0, 1.0], [1.0, 2.0, 1.0]),
    ([5.0, 0.5, 3.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
    ([30.0, 10.0], [3.0, 8.0]),
])
def test_expected_kl_matches_sampling(alpha, beta):
    assert phit.expected_kl(alpha, beta) == pytest.approx(monte_carlo_kl(alpha, beta), rel=0.02)


def test_same_dirichlet_gives_categories_minus_one_over_total():
    rng = np.random.default_rng(1)
    for v in [2, 10, 256]:
        alpha = rng.uniform(0.1, 5.0, v)
        assert phit.expected_kl(alpha, alpha) == pytest.approx((v - 1)/alpha.sum())


def test_batches_and_bad_arguments():
    alpha = np.array([[2.0, 1.0, 1.0], [1.0, 1.0, 4.0]])
    beta = np.array([[1.0, 2.0, 1.0], [3.0, 1.0, 1.0]])
    out = phit.expected_kl(alpha, beta)
    assert out.shape == (2,)
    assert out[1] == pytest.approx(phit.expected_kl(alpha[1], beta[1]))
    with pytest.raises(ValueError):
        phit.expected_kl([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        phit.expected_kl([1.0, 0.0], [1.0, 1.0])
