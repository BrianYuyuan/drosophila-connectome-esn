"""
Spectral-radius utilities shared by step 4 and the random controls.
"""
import time
import json

import numpy as np
import scipy.sparse as sp

from pathlib import Path
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs


def top_eigs(W, k=6, ncv=60, tol=1e-8, maxiter=1000, seed=0, report_every=500):
    """
    Largest-magnitude eigenvalues of a squatr sparse matrix (ARPACK).
    Return eigenvalues and eigenvectors sorted by |lambda| descending, plus a dict of run info.
    """
    n = W.shape[0]
    count = [0]
    t0 = time.perf_counter()

    def matvec(x):
        count[0] += 1
        if count[0] % report_every == 0:
            print(f"  ... {count[0]} matvecs, {time.perf_counter() - t0:.1f} s")
        return W @ x

    op = LinearOperator((n, n), matvec=matvec, dtype=W.dtype)
    v0 = np.random.default_rng(seed).standard_normal(n)

    try:
        vals, vecs = eigs(op, k=k, which="LM", ncv=ncv, tol=tol, maxiter=maxiter, v0=v0)
    except ArpackNoConvergence as err:
        print(f"ARPACK did not converge after {count[0]} matvecs; "
              f"converged so far: {err.eigenvalues}")
        raise

    order = np.argsort(-np.abs(vals))
    info = {"k": k, "ncv": ncv, "tol": tol, "maxiter": maxiter, "seed": seed, "n_matvec": count[0],"seconds": time.perf_counter() - t0}
    return vals[order], vecs[:, order], info

def residual(W, lam, v):
    """
    Relative residual ||Wv - lambda*v|| / (|lambda|*||v||)."""
    r = W @ v - lam * v
    return np.linalg.norm(r) / (abs(lam) * np.linalg.norm(v))

def scale_to_radius(W, rho0, rho_target, dtype=np.float32):
    """
    Linearly rescale W so that its spectral radius becomes rho_target.
    """
    return (W.astype(np.float64) * (rho_target / rho0)).astype(dtype)

def load_reservoir(processed_dir, min_weight, rho_target=0.99):
    """
    Load W_t{min_weight}.npz and rescale it to rho_target using the rho0 stored in spectral_t{min_weight}.json (no eigensolve needed).
    """
    processed_dir = Path(processed_dir)
    W = sp.load_npz(processed_dir / f"W_t{min_weight}.npz")
    report_path = processed_dir / f"spectral_t{min_weight}.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    if W.shape != tuple(report["shape"]) or W.nnz != report["nnz"]:
        raise ValueError(f"{report_path.name} does not match W_t{min_weight}.npz; "
                         "rerun step4 for this threshold")

    return scale_to_radius(W, report["rho0"], rho_target)