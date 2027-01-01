from pathlib import Path
from datetime import datetime
from spectral import top_eigs, residual, scale_to_radius, load_reservoir

import time
import json
import scipy

import numpy as np
import scipy.sparse as sp

MIN_WEIGHT = 1
RHO_TARGET = 0.99
PROCESSED = Path("data/processed")


def load_matrix(min_weight):
    """
    Load W_t{min_weight}.npz and cast to float64 for the eigensolver.
    """
    path = PROCESSED / f"W_t{min_weight}.npz"
    t0 = time.perf_counter()
    W = sp.load_npz(path)
    print(f"Loaded {path.name}: type={type(W).__name__}, dtype={W.dtype}, "
          f"shape={W.shape}, nnz={W.nnz:,}  ({time.perf_counter() - t0:.1f} s)")
    W = W.astype(np.float64)
    return W

def abs_sum_bound(W):
    """
    Upper bound on the spectral radius: min(max abs row sum, max abs col sum).
    """
    A = abs(W)
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    col_sums = np.asarray(A.sum(axis=0)).ravel()
    i_row, i_col = row_sums.argmax(), col_sums.argmax()
    print(f"Max abs row sum: {row_sums[i_row]:,.0f} (row {i_row})")
    print(f"Max abs col sum: {col_sums[i_col]:,.0f} (col {i_col})")
    bound = min(row_sums[i_row], col_sums[i_col])
    print(f"Spectral radius upper bound: {bound:,.0f}")
    return bound

def check_eigs(W, vals, vecs, rho0):
    """
    Residuals for every returned pair and an independent run on W^T.
    """
    residuals = []
    for i, lam in enumerate(vals):
        res = residual(W, lam, vecs[:, i])
        residuals.append(float(res))
        print(f"    residual[{i}] = {res:.2e}")
        assert res < 1e-6, f"residual too large for eigenvalue {i}"

    print("Cross-check on W^T (different v0):")
    vals_t, _, info_t = top_eigs(W.T.tocsr(), seed=1)
    print(f"    {info_t['n_matvec']} matvecs, {info_t['seconds']:.1f} s")
    mods, mods_t = np.abs(vals), np.abs(vals_t)
    rel = np.abs(mods - mods_t) / mods
    print(" max rel diff of top-k moduli:", f"{rel.max():.2e}")
    assert rel.max() < 1e-6, "W and W^T runs disagree"
    return {"residuals": residuals,
            "transpose_max_rel_diff": float(rel.max()),
            "transpose_solver": info_t}

def check_scaling(W, rho0, rho_target):
    """
    Scale to rho_target in float32 and re-measure the actual spectral radius.
    """
    Ws = scale_to_radius(W, rho0, rho_target)
    print(f"Scaled to target {rho_target}: dtype={Ws.dtype}, "
          f"factor={rho_target / rho0:.6e}")

    vals_s, _, info_s = top_eigs(Ws.astype(np.float64), seed=2)
    rho_s = abs(vals_s[0])
    rel = abs(rho_s - rho_target) / rho_target
    print(f"  rho after scaling = {rho_s:.10f}, rel diff = {rel:.2e}")
    assert rel < 1e-5, "scaled spectral radius is off target"
    return rho_s, info_s

def save_report(min_weight, W, bound, vals, info, checks, rho_target, rho_s, info_s):
    rho0 = float(abs(vals[0]))
    report = {
        "source": f"W_t{min_weight}.npz",
        "min_weight": min_weight,
        "shape": list(W.shape),
        "nnz": int(W.nnz),
        "abs_sum_bound": float(bound),
        "rho0": rho0,
        "top_eigenvalues": [[float(z.real), float(z.imag)] for z in vals],
        "modulus_ratios": [float(abs(z)) / rho0 for z in vals],
        "solver": info,
        "checks": checks,
        "scaling": {
            "rho_target": rho_target,
            "factor": rho_target / rho0,
            "rho_after_float32": float(rho_s),
            "rel_diff": abs(float(rho_s) - rho_target) / rho_target,
            "solver": info_s,
        },
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    path = PROCESSED / f"spectral_t{min_weight}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {path}")

    back = json.loads(path.read_text(encoding="utf-8"))
    assert back["rho0"] == rho0 and back["nnz"] == W.nnz, "JSON roundtrip failed"
    print("JSON roundtrip OK")

def verify_loader(min_weight):
    """
    Load through load_reservoir at two targets and re_measure rho each time.
    """
    for target in (0.99, 0.5):
        Ws = load_reservoir(PROCESSED, min_weight, target)
        vals_l, _, _ = top_eigs(Ws.astype(np.float64), seed=3)
        rho_l = abs(vals_l[0])
        rel = abs(rho_l - target) / target
        print(f"load_reservoir(target={target}): dtype={Ws.dtype}, "
              f"rho = {rho_l:.10f}, rel diff = {rel:.2e}")
        assert Ws.dtype == np.float32 and rel < 1e-5, "loader check failed"
    

def main():
    W = load_matrix(MIN_WEIGHT)
    bound = abs_sum_bound(W)

    vals, vecs, info = top_eigs(W)
    print(f"ARPACK: {info['n_matvec']} matvecs, {info['seconds']:.1f} s")
    for z in vals:
        print(f"  {z.real:+.6e} {z.imag:+.6e}j   |z| = {abs(z):.6e}")
    rho0 = float(abs(vals[0]))
    print(f"rho0 = {rho0:.10g}")
    assert rho0 <= bound, "rho0 exceeds the abs-sum bound"

    checks = check_eigs(W, vals, vecs, rho0)
    rho_s, info_s = check_scaling(W, rho0, RHO_TARGET)
    save_report(MIN_WEIGHT, W, bound, vals, info, checks, RHO_TARGET, rho_s, info_s)

    verify_loader(MIN_WEIGHT)

if __name__ == "__main__":
    main()