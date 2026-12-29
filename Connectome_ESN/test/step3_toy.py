import numpy as np
import pandas as pd
import scipy.sparse as sp


nodes = pd.DataFrame({
    "bodyId":   [101, 202, 303],
    "sign":     [1, -1, 1]
})

edges =  pd.DataFrame({
    "body_pre":     [101, 202, 101],
    "body_post":    [202, 303, 303],
    "weight":       [3, 2, 1],
    "sign":         [1, -1, 1],
})

id_index = pd.Index(nodes["bodyId"])
pre_idx = id_index.get_indexer(edges["body_pre"])
post_idx = id_index.get_indexer(edges["body_post"])
print("pre_idx: ", pre_idx)
print("post_idx: ", post_idx)

values = edges["sign"].to_numpy() * edges["weight"].to_numpy()
N = len(nodes)
W = sp.coo_array((values, (post_idx, pre_idx)), shape=(N, N)).tocsr()
print(W.toarray())

x = np.array([1.0, 0.0, 0.0])
print("W @ x =", W @ x)

print("data:   ", W.data)
print("indices:", W.indices)
print("indptr: ", W.indptr)
print("nnz:", W.nnz)

post_dup = np.append(post_idx, 1)
pre_dup = np.append(pre_idx, 0)
val_dup = np.append(values, 5)
W_dup = sp.coo_array((val_dup, (post_dup, pre_dup)), shape=(N, N)).tocsr()
print(W_dup.toarray())
print("edges:", len(val_dup), " nnz:", W_dup.nnz)