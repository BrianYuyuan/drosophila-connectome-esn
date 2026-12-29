from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
INTERIM_DIR = Path("data/interim")

ANNOT_PATH = RAW_DIR / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
NT_PATH = RAW_DIR / "body-neurotransmitters-male-cns-v1.0.feather"
OUT_PATH = INTERIM_DIR / "nodes.parquet"

GROUP_OF_SUPERCLASS = {

    "cb_intrinsic": "central_brain",
    "cb_sensory": "central_brain",
    "cb_motor": "central_brain",
    "cb_endocrine": "central_brain",
    "cb_efferent": "central_brain",

    "ol_intrinsic": "optic_lobe",
    "ol_sensory": "optic_lobe",

    "visual_projection": "ol_cb",
    "visual_centrifugal": "ol_cb",

    "descending_neuron": "crossing",
    "ascending_neuron": "crossing",
    "sensory_ascending": "crossing",
    "sensory_descending": "crossing",
    "efferent_ascending": "crossing",
    "efferent_descending": "crossing",
}

SIGN_OF_NT = {
    "acetylcholine": +1,
    "glutamate": +1,
    "gaba": -1,
    "histamine": -1,
    "dopamine": 0,
    "serotonin": 0,
    "octopamine": 0,
}

NT_FALLBACK = ["consensus_nt", "celltype_predicted_nt", "predicted_nt"]

def load_tables():
    annot_cols = ["bodyId", "status", "superclass", "class", "type"]
    nt_cols = ["body", "consensus_nt", "celltype_predicted_nt", "predicted_nt"]

    annot = pd.read_feather(ANNOT_PATH, columns=annot_cols)
    nt = pd.read_feather(NT_PATH, columns=nt_cols)

    print(f"annotations:        {len(annot):,} rows")
    print(f"neurotransmitters:  {len(nt):,} rows")
    return annot, nt

# annot, nt = load_tables()
# print(annot.dtypes)

def select_neurons(annot):
    traced = annot[annot["status"] == "Traced"].copy()
    traced["group"] = traced["superclass"].map(GROUP_OF_SUPERCLASS)

    is_kept = traced["group"].notna()
    dropped = traced[~is_kept]

    print(f"\nTraced bodies: {len(traced):,}")
    print(f"    kept:       {is_kept.sum():,}")
    print(f"    dropped:    {len(dropped):,}    (by superclass)")
    print(dropped["superclass"].value_counts(dropna=False).to_string())

    return traced[is_kept].copy()

# annot, nt = load_tables()
# neurons = select_neurons(annot)

def attach_nt(neurons, nt):
    merged =  neurons.merge(
        nt,
        left_on="bodyId",
        right_on="body",
        how="left",
        validate="one_to_one",
    )
    assert len(merged) == len(neurons), "merge changed the row count"
    merged = merged.drop(columns="body")

    n_missing = merged["consensus_nt"].isna().sum()
    print(f"\nNT merge: {len(merged):,} rows, {n_missing:,} neurons without an NT row")
    return merged

# annot, nt = load_tables()
# neurons = select_neurons(annot)
# df = attach_nt(neurons, nt)

def choose_nt(df):
    nt = pd.Series(index=df.index, dtype="str")
    source = pd.Series(index=df.index, dtype="str")

    print("\nNT fallback:")
    for col in NT_FALLBACK:
        candidate = df[col].mask(df[col] == "unclear")
        fill_here = nt.isna() & candidate.notna()
        nt[fill_here] = candidate[fill_here]
        source[fill_here] = col
        print(f"    {col:<24} filled {fill_here.sum():>8,}")
    print(f"    {'still undetermined':<24}      {nt.isna().sum():>8,}")
    
    df = df.copy()
    df["nt"] = nt
    df["nt_source"] = source
    return df

def assign_sign(df):
    unknown = set(df["nt"].dropna()) - set(SIGN_OF_NT)
    if unknown:
        raise ValueError(f"NT values not in SIGN_OF_NT: {unknown}")

    df = df.copy()
    df["sign"] = df["nt"].map(SIGN_OF_NT).fillna(0).astype("int8")
    df["nt_source"] = df["nt_source"].fillna("undetermined")

    print("\nSign counts:")
    print(df["sign"].value_counts().sort_index().to_string())
    return df

def check_and_report(df, n_expected):
    assert df["bodyId"].is_unique, "duplicate bodyId"
    assert df["sign"].isin([-1, 0, 1]).all(), "unexpected sign value"
    assert len(df) == n_expected, "row count changed since filtering"

    print("\nNeurons per group:")
    print(df["group"].value_counts().to_string())

    print("\nNT source:")
    print(df["nt_source"].value_counts().to_string())

    print("\nGroup x NT:")
    table = pd.crosstab(df["group"], df["nt"].fillna("undetermined"), margins=True)
    print(table.to_string())

def save_nodes(df):
    cols = ["bodyId", "group", "superclass", "class", "type", "nt", "nt_source", "sign"]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_parquet(OUT_PATH, index=False)
    print(f"\nSaved {len(df):,} nodes -> {OUT_PATH}")

def main():
    annot, nt = load_tables()
    neurons = select_neurons(annot)
    df = attach_nt(neurons, nt)
    df = choose_nt(df)
    df = assign_sign(df)
    check_and_report(df, n_expected=len(neurons))
    save_nodes(df)

if __name__ == "__main__":
    main()