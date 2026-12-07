"""Dirichlet distributions over categorical distributions, for analysis and
diagnostics (e.g. how different the distributions behind two sets of counts
are likely to be).
"""
import numpy as np
import scipy.special


def expected_kl(alpha, beta):
    """The expected KL divergence KL(p || q) in nats between a categorical
    p ~ Dirichlet(alpha) and an independent categorical q ~ Dirichlet(beta),

        E[KL] = sum_i (alpha_i/A)*(psi(alpha_i + 1) - psi(beta_i)) - psi(A + 1) + psi(B)

    where A and B are the sums of alpha and beta and psi is the digamma
    function. (E[p_i log p_i] = (alpha_i/A)*(psi(alpha_i + 1) - psi(A + 1)),
    and E[p_i log q_i] = E[p_i]*E[log q_i] by independence.) For two draws
    from the same Dirichlet it is (V - 1)/A for V categories, whatever the
    shape of alpha, so it measures the spread of the Dirichlets as much as
    the difference between them.

    alpha, beta: array-likes of positive concentrations of the same shape,
      the categories along the last axis. Leading axes are batch axes and
      give an array of expectations.
    """
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    if alpha.shape != beta.shape:
        raise ValueError("alpha and beta must have the same shape, got {} and {}".format(alpha.shape, beta.shape))
    if alpha.ndim == 0 or alpha.shape[-1] == 0:
        raise ValueError("alpha and beta need at least one category")
    if not (np.all(alpha > 0) and np.all(beta > 0)):
        raise ValueError("concentrations must be positive")
    a_total = alpha.sum(axis=-1)
    b_total = beta.sum(axis=-1)
    psi = scipy.special.digamma
    weighted = np.sum(alpha*(psi(alpha + 1) - psi(beta)), axis=-1)/a_total
    return weighted - psi(a_total + 1) + psi(b_total)
