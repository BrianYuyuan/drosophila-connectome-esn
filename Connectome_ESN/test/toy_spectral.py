import numpy as np
import scipy.sparse as sp

rng = np.random.default_rng(0)

N = 300
density = 0.05

A = sp.random_array((N, N), density=density, format="csr", rng=rng, data_sampler=rng.standard_normal)
print("shape:", A.shape, "nnz:", A.nnz, "dtype:", A.dtype)

lam = np.linalg.eigvals(A.toarray())

order = np.argsort(-np.abs(lam))
for z in lam[order[:6]]:
    print(f"{z.real:+.4f} {z.imag:+.4f}j    |z| = {abs(z):.4f}")

print("spectral radius:", np.abs(lam).max())
print("circular-law estimate:", np.sqrt(N * density * 1.0))

def power_iteration(M, n_iter, seed=1):
    """Plain power iteration; returns the stretch factor at every step."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(M.shape[0])
    v /= np.linalg.norm(v)              
    est = np.empty(n_iter)
    for k in range(n_iter):
        w = M @ v                       
        est[k] = np.linalg.norm(w)      
        v = w / est[k]                  
    return est

for n in (200, 2000):
    est = power_iteration(A, n)
    print(f"n_iter = {n}")
    print("  last 8 estimates:", np.round(est[-8:], 4))
    print("  geometric mean of 2nd half:", np.exp(np.log(est[n // 2:]).mean()))

from scipy.sparse.linalg import eigs, LinearOperator

rho_true = np.abs(lam).max()       


def counting_operator(M):
    """Wrap M so we can count how many mat-vec products ARPACK uses."""
    counter = {"n": 0}

    def matvec(x):
        counter["n"] += 1
        return M @ x

    op = LinearOperator(M.shape, matvec=matvec, dtype=M.dtype)
    return op, counter


op, counter = counting_operator(A)
v0 = np.random.default_rng(2).standard_normal(N) 
vals, vecs = eigs(op, k=6, which="LM", ncv=60, tol=1e-8, v0=v0)


order = np.argsort(-np.abs(vals))
vals, vecs = vals[order], vecs[:, order]

print("eigs top 6:")
for z in vals:
    print(f"{z.real:+.4f} {z.imag:+.4f}j   |z| = {abs(z):.4f}")

rho = np.abs(vals[0])
print("matvecs used:", counter["n"])
print("rho (eigs):", rho)
print("rel error vs dense:", abs(rho - rho_true) / rho_true)


v = vecs[:, 0]
res = np.linalg.norm(A @ v - vals[0] * v) / (abs(vals[0]) * np.linalg.norm(v))
print("residual:", res)

import time


def rho_dense(M):
    """Ground truth: all eigenvalues of the dense matrix."""
    return np.abs(np.linalg.eigvals(M.toarray())).max()


def rho_eigs(M, k, ncv=None, seed=0):
    """Spectral radius from ARPACK with a fixed start vector."""
    v0 = np.random.default_rng(seed).standard_normal(M.shape[0])
    vals = eigs(M, k=k, which="LM", ncv=ncv, v0=v0, return_eigenvectors=False)
    return np.abs(vals).max()


configs = [(1, None), (6, None), (6, 60)]     # (k, ncv)；None = scipy 默认值
n_wrong = {c: 0 for c in configs}
N2, n_trials = 2000, 10

t0 = time.perf_counter()
for s in range(n_trials):
    seed = 100 + s
    r = np.random.default_rng(seed)
    B = sp.random_array((N2, N2), density=0.01, format="csr",
                        rng=r, data_sampler=r.standard_normal)
    truth = rho_dense(B)
    line = f"seed {seed}: dense {truth:.6f}"
    for k, ncv in configs:
        est = rho_eigs(B, k, ncv)
        ok = abs(est - truth) / truth < 1e-8
        n_wrong[(k, ncv)] += not ok
        line += f" | {est:.6f}{' ' if ok else 'X'}"
    print(line)

print("wrong counts (k, ncv):", n_wrong)
print(f"elapsed: {time.perf_counter() - t0:.1f} s")