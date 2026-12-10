"""Block Krylov eigensolver for the KL operator (matrix-free friendly).

Problem: the n_modes largest eigenpairs of  M Q M c = lambda M c,  i.e. of the
operator K = Q M, which is self-adjoint in the M inner product <x, y>_M = x^T M y.

Why a block method: in matrix-free mode the cost of a product Q X is the n^2
kernel evaluations, almost independent of the number of columns of X (each
kernel value is reused for every column). ARPACK's Lanczos asks for one vector at
a time, so every Krylov vector costs a full pass over the n^2 pairs. A block
Krylov space built from blocks of b ~ 1.5 n_modes vectors reaches the same
accuracy in ~4-10 passes instead of ~30-60 (4x faster at n = 13k, 8 modes).

Algorithm (block Krylov / Rayleigh-Ritz with thick restart):
  V_0 random, M-orthonormal (n x b);  W_j = K V_j  (one block product each)
  V_{j+1} = M-orthonormalised W_j against all previous blocks
  Rayleigh-Ritz on span(V): H = V^T M W (small, dense), Ritz pairs (theta, V y)
  converged when ||K phi - theta phi||_M <= tol * theta_1 for the n_modes pairs
  restart (keeping the 2b best Ritz vectors and their images, no extra product)
  when the basis reaches ``max_blocks`` blocks.
"""

from __future__ import annotations

import warnings

import numpy as np

__all__ = ["block_krylov"]


def _mortho(X, Mx, Vs=(), drop=1e-12):
    """M-orthonormal basis of span(X) orthogonal to the blocks in Vs.

    Two rounds of block classical Gram-Schmidt, then a Gram-matrix
    eigen-orthonormalisation that drops directions lost to round-off
    (relative energy below ``drop``), done twice for stability.
    """
    if X.shape[1] == 0:
        return X
    scale = float(np.einsum("ij,ij->j", X, Mx(X)).max())
    for p in range(2):
        for _ in range(2):
            for V in Vs:
                X = X - V @ (V.T @ Mx(X))
        G = X.T @ Mx(X)
        w, U = np.linalg.eigh(0.5 * (G + G.T))
        w, U = w[::-1], U[:, ::-1]  # strongest directions first (callers may truncate)
        keep = w > (drop * scale if p == 0 else 1e-2)
        X = X @ (U[:, keep] / np.sqrt(w[keep]))
        if X.shape[1] == 0:
            break
    return X


def block_krylov(qmat, M, k: int, *, tol: float = 1e-10, block: int | None = None,
                 max_blocks: int = 10, maxiter: int = 500, stall: int = 8, seed: int = 0, callback=None):
    """Largest ``k`` eigenpairs of  M Q M c = lambda M c  given ``qmat(X) = Q @ X``.

    Parameters
    ----------
    qmat
        Callable returning ``Q @ X`` for an (n, m) array (matrix-free or dense).
    M
        Sparse mass matrix, or 1D lumped weights.
    block
        Block size b (default ``k + max(4, k // 2)``).
    max_blocks
        Basis size before a thick restart, in blocks (memory ~ 2 * max_blocks * b * n doubles).
    stall
        Stop (with a warning) when the residual has not halved for this many
        iterations and is already below ``max(1e3 tol, 1e-5)``.
    callback
        Optional ``callback(products, ritz_values, residual)`` called at every
        iteration (e.g. to record the convergence history).

    Returns
    -------
    lam (k,), phi (n, k) M-orthonormal, info dict (block products, columns, restarts).
    """
    if np.ndim(M) == 1:
        w = np.asarray(M, dtype=float)
        Mx = lambda X: w[:, None] * X  # noqa: E731
    else:
        Mx = lambda X: M @ X  # noqa: E731
    n = M.shape[0]
    b = min(block or k + max(4, k // 2), n)
    rng = np.random.default_rng(seed)

    V = _mortho(rng.standard_normal((n, b)), Mx)
    Vs, Ws = [V], [np.asarray(qmat(Mx(V)))]
    info = dict(block_size=b, products=1, columns=V.shape[1], restarts=0)
    best, since_best = np.inf, 0
    for it in range(maxiter):
        Vall, Wall = np.hstack(Vs), np.hstack(Ws)
        H = Vall.T @ Mx(Wall)
        theta, Y = np.linalg.eigh(0.5 * (H + H.T))
        theta, Y = theta[::-1], Y[:, ::-1]
        kk = min(k, theta.size)
        phi, kphi = Vall @ Y[:, :kk], Wall @ Y[:, :kk]
        R = kphi - phi * theta[:kk]
        res = np.sqrt(np.maximum(np.einsum("ij,ij->j", R, Mx(R)), 0.0))
        rel = float(res.max() / max(theta[0], 1e-300))
        if callback is not None:
            callback(info["products"], theta[:kk].copy(), rel)
        if kk == k and rel <= tol:
            info.update(iterations=it, residual=rel)
            return theta[:k], phi, info
        # stagnation: the operator itself is inexact (e.g. mixed precision) and the
        # residual has reached its noise floor; return the converged-as-possible pairs
        if rel < 0.5 * best:
            best, since_best = rel, 0
        else:
            since_best += 1
        if kk == k and since_best >= stall and rel <= max(1e3 * tol, 1e-5):
            warnings.warn(f"block Krylov stagnated at residual {rel:.1e} (tol {tol:.0e}); "
                          "the covariance products are probably inexact (mixed precision)", RuntimeWarning, stacklevel=3)
            info.update(iterations=it, residual=rel, stagnated=True)
            return theta[:k], phi, info
        if len(Vs) >= max_blocks:  # thick restart: keep the best Ritz vectors and their images
            keep = max(min(Vall.shape[1], 2 * b), Vall.shape[1] // 2)
            Vs, Ws = [Vall @ Y[:, :keep]], [Wall @ Y[:, :keep]]
            info["restarts"] += 1
        new = _mortho(Ws[-1], Mx, Vs)
        if new.shape[1] < max(1, b // 2):
            # Krylov space exhausted (remaining spectrum at round-off): add random directions
            new = _mortho(np.hstack([new, rng.standard_normal((n, b - new.shape[1]))]), Mx, Vs)
        new = new[:, :b]
        Vs.append(new)
        Ws.append(np.asarray(qmat(Mx(new))))
        info["products"] += 1
        info["columns"] += new.shape[1]
    raise RuntimeError(f"block Krylov did not converge in {maxiter} iterations (residual {res.max() / theta[0]:.1e})")
