from pathlib import Path

import pandas as pd

INTERIM_DIR = Path("data/interim")
NODES_PATH = INTERIM_DIR / "nodes.parquet"
EDGES_IN_PATH = INTERIM_DIR / "edges_annotated.parquet"
OUT_PATH = INTERIM_DIR / "edges_signed.parquet"

def load_tables():
    nodes = pd.read_parquet(NODES_PATH)
    edges = pd.read_parquet(EDGES_IN_PATH)
    # print("columns:", edges.columns.tolist())
    # print("index names:", edges.index.names)

    print("nodes:", nodes.shape)
    print("edges:", edges.shape)
    # print(edges.dtypes)
    # print(edges.head(10))
    # print(f"edges memory: {edges.memory_usage(deep=True).sum() / 1e9:.2f} GB")

    n_dup = edges.duplicated(subset=["body_pre", "body_post"]).sum()
    assert n_dup == 0, f"{n_dup:,} duplicate (pre, post) pairs"

    return nodes, edges

def drop_self_loops(edges):
    is_self = edges["body_pre"] == edges["body_post"]
    n_self = is_self.sum()
    print(f"\nself-loops removed: {n_self:,}")
    edges = edges[~is_self].reset_index(drop=True)
    return edges

def filter_to_nodes(edges, nodes):
    # keep edges where both ends are in the nodes
    node_ids = nodes["bodyId"]

    pre_in = edges["body_pre"].isin(node_ids)
    post_in = edges["body_post"].isin(node_ids)
    keep = pre_in & post_in

    total_syn = edges["weight"].sum()

    print(f"\nedges before filtering: {len(edges):,}")
    print(f"    pre in nodes:   {pre_in.sum():,}")
    print(f"    post in nodes:  {post_in.sum():,}")
    print(f"    both in nodes:  {keep.sum():,}")

    edges = edges[keep].reset_index(drop=True)

    kept_syn = edges["weight"].sum()
    print(f"synapses kept: {kept_syn:,} of {total_syn:,} ({kept_syn / total_syn:.1%})")
    return edges

def attach_sign(edges, nodes):
    # look up the presynaptic neuron's sign
    edges = edges.copy()
    sign_of_body =  nodes.set_index("bodyId")["sign"]
    edges["sign"] = edges["body_pre"].map(sign_of_body)
    assert edges["sign"].notna().all(), "some presynaptic bodies have no sign"

    print("\nedges / synapses by presynaptic sign:")
    print(edges.groupby("sign")["weight"].agg(["size", "sum"]).to_string())

    # drop outgoing edges of sign-0 neurons (they can still receive input)
    edges = edges[edges["sign"] != 0].reset_index(drop=True)
    print(f"\nedges remaining: {len(edges):,}")

    # print(edges.dtypes)
    return edges

def explore_weights(edges, nodes):
    w = edges["weight"]
    n_syn = w.sum()

    print("\nweight quantiles:")
    print(w.quantile([0.5, 0.75, 0.9, 0.99, 0.999]).to_string())
    print(f"max: {w.max():,}")

    print("\nnumber of edges with weight == k:")
    print(w.value_counts().sort_index().head(10).to_string())

    print("\nkeep edges with weight >= t:")
    for t in [1, 2, 3, 5, 10]:
        kept = w >= t
        touched = pd.concat([edges.loc[kept, "body_pre"], edges.loc[kept, "body_post"]]).nunique()
        print(f"    t={t:>2}: edges {kept.sum():>11,} ({kept.mean():6.1%})"
            f"    synapses {w[kept].sum() / n_syn:6.1%}"
            f"    nodes with >=1 edge {touched:>7,}")

    for t in [1, 3, 5]:
        e = edges[edges["weight"] >= t]
        has_in = nodes["bodyId"].isin(e["body_post"])
        has_out = nodes["bodyId"].isin(e["body_pre"])
        print(f"\nt={t}")
        print(pd.crosstab(has_in, has_out, rownames=["has_in"], colnames=["has_out"]).to_string())

def check_and_report(edges, nodes):
    assert (edges["body_pre"] != edges["body_post"]).all(), "self-loop left"
    assert edges["sign"].isin([-1, 1]).all(), "unexpected sign value"
    assert (edges["weight"] >= 1).all(), "non_positive weight"
    assert edges["body_pre"].isin(nodes["bodyId"]).all(), "pre not in nodes"
    assert edges["body_post"].isin(nodes["bodyId"]).all(), "post not in nodes"

    n_nodes = len(nodes)
    n_edges = len(edges)

    print("\n==== Step 2 summary")
    print(f"nodes:                  {n_nodes:,}")
    print(f"edges:                  {n_edges:,}")
    print(f"synapses:               {edges['weight'].sum():,}")
    print(f"density:                {n_edges / n_nodes**2:.2e}")
    print(f"mean degree (in = out): {n_edges / n_nodes:.1f}")
    print(f"inhibitory edges:       {(edges['sign'] == -1).mean():.1%}")

def save_edges(edges):
    edges[["body_pre", "body_post", "weight", "sign"]].to_parquet(OUT_PATH, index=False)
    print(f"\nSaved {len(edges):,} edges -> {OUT_PATH}")

def main():
    nodes, edges = load_tables()
    edges = drop_self_loops(edges)
    edges = filter_to_nodes(edges, nodes)
    edges = attach_sign(edges, nodes)
    # explore_weights(edges, nodes) # used to choose min_weight; not needed for the pipeline
    check_and_report(edges, nodes)
    save_edges(edges)

if __name__ == "__main__":
    main()