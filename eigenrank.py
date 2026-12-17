"""
eigenrank.py
============
Core library for ranking Deadlock heroes with the dominant eigenvector of a
matchup matrix (Keener's method).

Notation used throughout (the same as in the paper):

  n        number of heroes
  W[i, j]  number of matches hero i WON against enemy hero j
  M[i, j]  number of matches hero i PLAYED against enemy hero j
           (so W[i, j] + W[j, i] = M[i, j] = M[j, i])
  A[i, j]  matchup score of hero i against hero j (Laplace-smoothed win rate)
           A[i, j] = (W[i, j] + 1) / (M[i, j] + 2),   A[i, i] = 0
  r        ranking vector, the Perron (dominant) eigenvector of A:
           A r = lambda_1 r,  r_i > 0,  sum(r) = 1
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# 1. Building the matchup matrix
# --------------------------------------------------------------------------
def build_matchup_matrix(W: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Return the Laplace-smoothed matchup matrix A.

    The "+1 / +2" (Laplace's rule of succession) keeps every off-diagonal
    entry strictly between 0 and 1, even for pairs with very few matches.
    A diagonal of zeros means a hero is never compared with itself.
    """
    W = np.asarray(W, dtype=float)
    M = np.asarray(M, dtype=float)
    if W.shape != M.shape or W.shape[0] != W.shape[1]:
        raise ValueError("W and M must be square matrices of the same size")
    A = (W + 1.0) / (M + 2.0)
    np.fill_diagonal(A, 0.0)
    return A


def is_positive_off_diagonal(A: np.ndarray) -> bool:
    """True if every off-diagonal entry is > 0 (makes A irreducible and,
    for n >= 3, primitive, so the Perron-Frobenius theorem applies)."""
    off = A[~np.eye(A.shape[0], dtype=bool)]
    return bool(np.all(off > 0))


# --------------------------------------------------------------------------
# 2. Power iteration (written by hand, no numpy.linalg)
# --------------------------------------------------------------------------
@dataclass
class PowerIterationResult:
    eigenvalue: float
    eigenvector: np.ndarray
    iterations: int
    converged: bool
    history: list = field(default_factory=list)   # ||x_k - x_{k-1}||_1
    eigenvalue_history: list = field(default_factory=list)
    seconds: float = 0.0


def power_iteration(A, tol=1e-12, max_iter=10_000, x0=None):
    """Dominant eigenpair of a nonnegative matrix A.

    x_{k+1} = A x_k / ||A x_k||_1   (entries keep summing to 1)
    lambda  = ||A x_k||_1           (valid because x_k >= 0)
    Stop when ||x_{k+1} - x_k||_1 < tol.
    """
    n = A.shape[0]
    x = np.full(n, 1.0 / n) if x0 is None else x0 / np.sum(x0)
    history, lam_hist = [], []
    lam = 0.0
    t0 = time.perf_counter()
    for k in range(1, max_iter + 1):
        y = A @ x                       # matrix-vector product
        lam = float(np.sum(y))          # ||y||_1 since y >= 0
        x_new = y / lam                 # normalise
        diff = float(np.sum(np.abs(x_new - x)))
        history.append(diff)
        lam_hist.append(lam)
        x = x_new
        if diff < tol:                  # converged
            secs = time.perf_counter() - t0
            return PowerIterationResult(lam, x, k, True,
                                        history, lam_hist, secs)
    secs = time.perf_counter() - t0
    return PowerIterationResult(lam, x, max_iter, False,
                                history, lam_hist, secs)


def numpy_dominant_eigenpair(A: np.ndarray):
    """Reference answer from numpy.linalg.eig (full eigendecomposition).
    Returns (lambda_1, r normalised to sum 1, all eigenvalues sorted by |.|,
    seconds)."""
    t0 = time.perf_counter()
    vals, vecs = np.linalg.eig(A)
    secs = time.perf_counter() - t0
    order = np.argsort(-np.abs(vals))
    vals, vecs = vals[order], vecs[:, order]
    lam1 = float(np.real(vals[0]))
    v = np.real(vecs[:, 0])
    v = v / np.sum(v)                    # fixes the sign and the scale
    return lam1, v, vals, secs


# --------------------------------------------------------------------------
# 3. Ranking helpers
# --------------------------------------------------------------------------
def keener_rank(W: np.ndarray, M: np.ndarray, tol: float = 1e-12):
    A = build_matchup_matrix(W, M)
    res = power_iteration(A, tol=tol)
    return A, res


def win_rates(W: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Plain overall win rate of every hero: sum_j W[i,j] / sum_j M[i,j]."""
    return W.sum(axis=1) / M.sum(axis=1)


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Rank 1 = highest score."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = ranks_from_scores(a), ranks_from_scores(b)
    n = len(a)
    d2 = np.sum((ra - rb) ** 2)
    return 1.0 - 6.0 * d2 / (n * (n * n - 1))


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return float(s) / (n * (n - 1) / 2)


def hardest_enemies(A: np.ndarray, i: int, k: int = 3) -> list[int]:
    """Indices of the k enemies against whom hero i has the lowest A[i, j]."""
    scores = A[i].copy()
    scores[i] = np.inf
    return list(np.argsort(scores)[:k])
