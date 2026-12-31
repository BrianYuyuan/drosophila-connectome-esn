from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

DATA_DIR = Path("data")
NODES_PATH = DATA_DIR / "interim" / "nodes.parquet"
EDGES_PATH = DATA_DIR / "interim" / "edges_signed.parquet"
OUT_DIR = DATA_DIR / "processed"

MIN_WEIGHT = 1

def build_index(nodes: pd.DataFrame) -> pd.DataFrame:
    """
    Sort nodes by bodyId and add a matrix index column idx (0...N-1).
    """
    node_index = nodes.sort_values("bodyId").reset_index(drop=True)
    node_index.insert(0, "idx", np.arange(len(node_index), dtype=np.int32))
    
    assert node_index["bodyId"].is_unique
    assert node_index["bodyId"].is_monotonic_increasing
    assert (node_index["idx"].to_numpy() == np.arange(len(node_index))).all()

    return node_index

def load_edges(min_weight: int = 1) -> pd.DataFrame:
    """
    Load the signed edge table and keep edges with weight >= min_weight.
    """
    edges = pd.read_parquet(EDGES_PATH)
    edges = edges[edges["weight"] >= min_weight].reset_index(drop=True)
    return edges

def edges_to_coords(edges: pd.DataFrame, node_index: pd.DataFrame):
    """
    Map bodyIds to matrix indices and compute signed value.
    Return post_idx (rows), pre_idx (cols), values (float32).
    """
    id_index = pd.Index(node_index["bodyId"])
    post_idx = id_index.get_indexer(edges["body_post"]).astype(np.int32)
    pre_idx = id_index.get_indexer(edges["body_pre"]).astype(np.int32)
    assert (post_idx >= 0).all() and (pre_idx >= 0).all(), "bodyId not found in node_index"

    assert edges["weight"].max() < 2**24, "weight too large for exact float32"
    values = (edges["sign"].to_numpy() * edges["weight"].to_numpy()).astype(np.float32)
    return post_idx, pre_idx, values

def build_matrix(post_idx, pre_idx, values, n: int) -> sp.csr_array:
    """
    Build W[post, pre] = sign(pre) * weight as a CSR sparse array.
    """
    W = sp.coo_array((values, (post_idx, pre_idx)), shape=(n, n)).tocsr()
    return W

def matrix_stats(W: sp.csr_array) -> dict:
    """
    Basic counts of a signed connectivity matrix. 
    """
    n = W.shape[0]
    out_degree = np.bincount(W.indices, minlength=n)
    in_degree = np.diff(W.indptr)
    return {
        "n": n,
        "nnz": W.nnz,
        "density": W.nnz / (n * n),
        "n_pos": int((W.data > 0).sum()),
        "n_neg": int((W.data < 0).sum()),
        "total_synapses": int(np.abs(W.data).sum(dtype=np.float64)),
        "diag_nnz": int(np.count_nonzero(W.diagonal())),
        "empty_rows": int((in_degree == 0).sum()),
        "empty_cols": int((out_degree == 0).sum()),
    }

def check_against_edges(stats: dict, edges: pd.DataFrame) -> None:
    """
    Assert that matrix counts match the edge table.
    """
    assert stats["nnz"] == len(edges), "nnz != number of edges (duplicates?)"
    assert stats["n_pos"] == int((edges["sign"] > 0).sum()), "positive count mismatch"
    assert stats["n_neg"] == int((edges["sign"] < 0).sum()), "negative count mismatch"
    assert stats["total_synapses"] == int(edges["weight"].sum()), "synapses total mismatch"
    assert stats["diag_nnz"] == 0, "diagonal should be empty (self-loops removed)"
    print("check_against_edges: all passed")

####
def explore_output_less(W, node_index):
    out_degree = np.bincount(W.indices, minlength=W.shape[0])
    no_out = node_index[(out_degree == 0) & (node_index["sign"] != 0)]
    print(f"no out-edges but sign != 0: {len(no_out):,}")
    print(no_out["superclass"].value_counts())

    print(no_out["type"].value_counts().head(10))

    raw = pd.read_parquet(DATA_DIR / "interim" / "edges_annotated.parquet", columns=["body_pre"])
    had_out = no_out["bodyId"].isin(raw["body_pre"])
    print(f"had out-edges before node filtering: {int(had_out.sum()):,} / {len(no_out):,}")
####

def check_column_signs(W: sp.csr_array, node_index: pd.DataFrame) -> None:
    """
    Every nonzero in column j must have the sign of neuron j.
    """
    Wc = W.tocsc()
    col_counts = np.diff(Wc.indptr)
    col_of_entry = np.repeat(np.arange(Wc.shape[1]), col_counts)
    expected = node_index["sign"].to_numpy()[col_of_entry]
    assert (np.sign(Wc.data) == expected).all(), "column sign mismatch"

    zero_sign = node_index["sign"].to_numpy() == 0
    assert (col_counts[zero_sign] == 0).all(), "sign-0 column not empty"
    print("check_column_signs: all passed")

def spot_check_edges(W, edges, node_index, n_samples: int = 1000, seed: int = 0) -> None:
    """
    Randomly sample edges and check W[post, pre] == sign * weight.
    """
    rng = np.random.default_rng(seed)
    sample = edges.iloc[rng.choice(len(edges), size=n_samples, replace=False)]

    id_index = pd.Index(node_index["bodyId"])
    rows = id_index.get_indexer(sample["body_post"])
    cols = id_index.get_indexer(sample["body_pre"])
    want = (sample["sign"] * sample["weight"]).to_numpy()

    for r, c, w in zip(rows, cols, want):
        assert W[r, c] == w, f"mismatch at ({r}, {c}): {W[r,c]} != {w}"
    print(f"spot_check_edges: {n_samples} random edges matched "
          f"(weight range in sample: {sample['weight'].min()}-{sample['weight'].max()})")

def save_outputs(W, node_index, min_weight: int):
    """
    Save W as .npz (name includes threshold) and node_index as .parquet.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w_path = OUT_DIR / f"W_t{min_weight}.npz"
    idx_path = OUT_DIR / "node_index.parquet"
    sp.save_npz(w_path, W)
    node_index.to_parquet(idx_path, index=False)
    return w_path, idx_path

def check_roundtrip(W, node_index, w_path, idx_path) -> None:
    """
    Reload saved files and confirm they equal the in-memory objects.
    """
    W2 = sp.csr_array(sp.load_npz(w_path))
    assert W2.shape == W.shape and W2.dtype == W.dtype
    assert np.array_equal(W2.data, W.data), "data differs"
    assert np.array_equal(W2.indices, W.indices), "indicies differ"
    assert np.array_equal(W2.indptr, W.indptr), "indptr differs"

    ni2 = pd.read_parquet(idx_path)
    pd.testing.assert_frame_equal(ni2, node_index)
    print(f"check_roundtrip: passed  (W on disk: {w_path.stat().st_size / 1e6:.1f} MB)")

def main():
    nodes = pd.read_parquet(NODES_PATH)
    node_index = build_index(nodes)
    print(f"N = {len(node_index):,}")

    edges = load_edges(MIN_WEIGHT)
    print(f"edges (weight >= {MIN_WEIGHT}): {len(edges):,}")
    post_idx, pre_idx, values = edges_to_coords(edges, node_index)
    W = build_matrix(post_idx, pre_idx, values, len(node_index))

    stats = matrix_stats(W)
    for k, v in stats.items():
        print(f"{k:>15}: {v:.3e}" if isinstance(v, float) else f"{k:>15}: {v:,}")
    check_against_edges(stats, edges)
    check_column_signs(W, node_index)
    spot_check_edges(W, edges, node_index)

    w_path, idx_path = save_outputs(W, node_index, MIN_WEIGHT)
    print(f"saved: {w_path}  {idx_path}")
    check_roundtrip(W, node_index, w_path, idx_path)

if __name__ == "__main__":
    main()