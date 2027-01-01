import json
import time

from pathlib import Path

import numpy as np
import scipy.sparse as sp

PROCESSED_DIR = Path("data/processed")
MIN_WEIGHT = 1
BASE_SEED = 20261231
NULL_CODES = {"C1": 1, "C2": 2, "R1": 3, "R2": 4}


def load_connectome(processed_dir, min_weight):
    """
    Load the unscaled connectome W_t{min_weight}.npz and its stored rho0.
    """
    processed_dir = Path(processed_dir)
    W = sp.load_npz(processed_dir / f"W_t{min_weight}.npz")
    report = json.loads((processed_dir / f"spectral_t{min_weight}.json").read_text(encoding="utf-8"))
    return W, report["rho0"]

def weight_stats(W):
    """
    Summary of the nonzero weights, plus random-matrix predictions for a control
    whose entries land in random rows: outlier ~ sum(W)/N, bulk radius ~ sqrt(sum(W^2)/N).
    """
    n = W.shape[0]
    w = W.data.astype(np.float64)
    total = w.sum()   
    total_sq = (w * w).sum()
    return {
        "n": n,
        "nnz": w.size,
        "frac_pos": float(np.mean(w > 0)),
        "mean_signed": float(w.mean()),
        "mean_abs": float(np.abs(w).mean()),
        "rms": float(np.sqrt(np.mean(w * w))),
        "pred_outlier": float(total / n),
        "pred_bulk": float(np.sqrt(total_sq / n)),
    }

###
def print_weight_stats(s, rho0):
    print(f"frac positive edges : {s['frac_pos']:.4f}")
    print(f"mean signed weight  : {s['mean_signed']:.4f}")
    print(f"mean |weight|       : {s['mean_abs']:.4f}")
    print(f"rms weight          : {s['rms']:.4f}")
    print(f"mean / rms          : {s['mean_signed'] / s['rms']:.4f}")
    print()
    print("Predictions for a row-randomized control (e.g. R2):")
    print(f"  outlier  ~ sum(W)/N          = {s['pred_outlier']:.2f}")
    print(f"  bulk     ~ sqrt(sum(W^2)/N)  = {s['pred_bulk']:.2f}")
    print(f"  outlier / bulk               = {s['pred_outlier'] / s['pred_bulk']:.3f}")
    print(f"Prediction for C1 (N(0,1) weights): bulk ~ sqrt(nnz/N) = {np.sqrt(s['nnz'] / s['n']):.2f}, no outlier")
    print(f"Connectome rho0 (from step 4)       = {rho0:.2f}")
###

def make_rng(null, rep):
    """
    Deterministic, non-overlapping random stream for each (control, rep).
    """
    return np.random.default_rng([BASE_SEED, NULL_CODES[null], rep])

def standard_normal_nonzero(rng, size):
    """
    N(0,1) float32 draws with exact zeros redrawn.
    """
    x = rng.standard_normal(size, dtype=np.float32)
    zero = x == 0
    while zero.any():
        x[zero] = rng.standard_normal(int(zero.sum()), dtype=np.float32)
        zero = x == 0
    return x

def make_r1(W, rng):
    """
    R1: keep every position and its sign (Dale's law holds automatically);
    shuffle weights among positive edges and, separately, among negative edges,
    so total excitatory and inhibitory weight are unchanged.
    """
    data = W.data.copy()
    for mask in (data > 0, data < 0):       
        data[mask] = rng.permutation(data[mask])
    return sp.csr_array((data, W.indices.copy(), W.indptr.copy()), shape=W.shape)

def make_r2(W, rng):
    """
    R2: each presynaptic neuron (column) keeps its out-degree, sign and weights, but
    its postsynaptic targets are redrawn uniformly without replacement, excluding itself.
    """
    n = W.shape[0]
    Wc = W.tocsc()                          
    indptr = Wc.indptr.tolist()             
    new_rows = np.empty_like(Wc.indices)

    for j in range(n):
        start, end = indptr[j], indptr[j + 1]
        k = end - start
        if k == 0:
            continue                        
        rows = rng.choice(n - 1, size=k, replace=False)
        rows[rows >= j] += 1                
        new_rows[start:end] = rows

    R = sp.csc_array((Wc.data, new_rows, Wc.indptr), shape=W.shape)
    return R.tocsr()

def make_c1(W, rng, margin=50_000):
    """
    C1: nnz distinct off-diagonal positions drawn uniformly at random, 0 <= weights <= 1.
    """
    n, m = W.shape[0], W.nnz
    lin = rng.integers(0, n * n, size=m + margin, dtype=np.int64)   
    lin = lin[lin // n != lin % n]                                   
    lin = np.unique(lin)                                             
    if lin.size < m:
        raise RuntimeError(f"only {lin.size} unique positions, need {m}; increase margin")
    lin = rng.permutation(lin)[:m]                                   
    rows = (lin // n).astype(np.int32)
    cols = (lin % n).astype(np.int32)
    data = standard_normal_nonzero(rng, m)
    return sp.coo_array((data, (rows, cols)), shape=W.shape).tocsr()

def make_c2(W, rng):
    """
    C2: connectome topology, 0 <= weights <= 1 (no Dale's law).
    """
    data = standard_normal_nonzero(rng, W.nnz)
    return sp.csr_array((data, W.indices.copy(), W.indptr.copy()), shape=W.shape)

def degree_counts(M):
    """
    In-degree (per row) and out-degree (per column) of a CSR matrix.  
    """
    n = M.shape[0]
    in_deg = np.diff(M.indptr)
    out_deg = np.bincount(M.indices, minlength=n)
    return in_deg, out_deg

def sign_counts_per_column(M):
    """
    Number of positive and negative entries in each column of a CSR matrix.
    """
    n = M.shape[0]
    pos = np.bincount(M.indices[M.data > 0], minlength=n)
    neg = np.bincount(M.indices[M.data < 0], minlength=n)
    return pos, neg

def check_control(W, R, null):
    """
    Hard checks that control R keeps the invariants its design promises.
    Raises AssertionError on the first failure; returns reported (not asserted) degree stats.
    """
    assert R.shape == W.shape, "shape mismatch"
    assert R.nnz == W.nnz, f"nnz {R.nnz} != {W.nnz}"
    assert R.dtype == np.float32, f"dtype is {R.dtype}"
    assert R.has_canonical_format, "indices not sorted or duplicate entries present"
    assert np.count_nonzero(R.data == 0) == 0, "explicit zeros stored"
    assert np.count_nonzero(R.diagonal()) == 0, "nonzero diagonal"

    if null in ("R1", "R2"):
        pos, neg = sign_counts_per_column(R)
        assert not np.any((pos > 0) & (neg > 0)), "a column has both signs (Dale violated)"
        pos0, neg0 = sign_counts_per_column(W)
        assert np.array_equal(pos, pos0) and np.array_equal(neg, neg0), "per-column sign counts changed"

    if null in ("R1", "C2"):
        assert np.array_equal(R.indptr, W.indptr), "topology changed (indptr)"
        assert np.array_equal(R.indices, W.indices), "topology changed (indices)"

    if null == "R1":
        assert np.array_equal(np.sign(R.data), np.sign(W.data)), "signs moved"
        assert np.array_equal(np.sort(R.data[R.data > 0]), np.sort(W.data[W.data > 0])), "positive weight multiset changed"
        assert np.array_equal(np.sort(R.data[R.data < 0]), np.sort(W.data[W.data < 0])), "negative weight multiset changed"

    if null == "R2":
        oR = np.lexsort((R.data, R.indices))   
        oW = np.lexsort((W.data, W.indices))
        assert np.array_equal(R.indices[oR], W.indices[oW]), "out-degree sequence changed"
        assert np.array_equal(R.data[oR], W.data[oW]), "per-column weight multiset changed"

    w = R.data.astype(np.float64)
    in_deg, out_deg = degree_counts(R)
    return {
        "empty_rows": int(np.sum(in_deg == 0)),
        "empty_cols": int(np.sum(out_deg == 0)),
        "max_in_deg": int(in_deg.max()),
        "max_out_deg": int(out_deg.max()),
        "frac_pos": float(np.mean(w > 0)),
        "mean": float(w.mean()),
        "std": float(w.std()),
    }


def main():
    W, rho0 = load_connectome(PROCESSED_DIR, MIN_WEIGHT)
    print(f"Loaded W_t{MIN_WEIGHT}: {type(W).__name__}, shape {W.shape}, nnz {W.nnz:,}, dtype {W.dtype}")
    print_weight_stats(weight_stats(W), rho0)

    in0, out0 = degree_counts(W)
    print(f"\nConnectome: empty rows {np.sum(in0 == 0)}, empty cols {np.sum(out0 == 0)}, "
          f"max in-degree {in0.max()}, max out-degree {out0.max()}")

    for null, maker in [("C1", make_c1), ("C2", make_c2), ("R1", make_r1)]:
        t0 = time.perf_counter()
        R = maker(W, make_rng(null, 0))
        dt = time.perf_counter() - t0
        print(f"\n{null} (rep 0): generated in {dt:.1f} s")

        t0 = time.perf_counter()
        stats = check_control(W, R, null)
        print(f"  all checks passed ({time.perf_counter() - t0:.1f} s)")
        print(f"  empty rows {stats['empty_rows']}, empty cols {stats['empty_cols']}, "
              f"max in-degree {stats['max_in_deg']}, max out-degree {stats['max_out_deg']}")
        print(f"  frac positive {stats['frac_pos']:.4f}, mean {stats['mean']:.4f}, std {stats['std']:.4f}")

if __name__ == "__main__":
    main()