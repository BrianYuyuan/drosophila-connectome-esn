"""
Inspect the MaleCNS v1.0 flat-connectome files and build a first filtered edge list.

Usage:  python inspect_malecns.py data/raw
Needs:  pip install pandas pyarrow

The 1.1 GB edge table is memory-mapped and filtered in Arrow, so it never has to
be fully loaded into pandas.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
OUT = RAW.parent / "interim"
OUT.mkdir(parents=True, exist_ok=True)

F_ANN = RAW / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
F_NT = RAW / "body-neurotransmitters-male-cns-v1.0.feather"
F_W = RAW / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"


def show_schema(path: Path) -> pa.Table:
    """Feather v2 is an Arrow IPC file: memory-map it and print schema + row count."""
    table = feather.read_table(path, memory_map=True)
    print(f"\n==== {path.name}  ({table.num_rows:,} rows)")
    print(table.schema)
    return table


def describe_small(df: pd.DataFrame, name: str) -> None:
    print(f"\n---- {name}: head")
    print(df.head(5).to_string())
    for col in df.columns:
        s = df[col]
        # 过滤 1：只看"文本类"的列（object / 字符串 / 分类），跳过数值列
        if not (s.dtype == object or pd.api.types.is_string_dtype(s)
                or isinstance(s.dtype, pd.CategoricalDtype)):
            continue
        # 过滤 2：取第一个非空值，如果是数组/列表就跳过（无法哈希，会报错）
        first = s.dropna().iloc[0] if s.notna().any() else None
        if isinstance(first, (list, tuple, np.ndarray)):
            continue
        n = s.nunique(dropna=False)
        if n <= 40:
            print(f"\n[{name}.{col}] {n} distinct values")
            print(s.value_counts(dropna=False).to_string())


# 1) Small per-neuron tables: load fully
ann = show_schema(F_ANN).to_pandas()
describe_small(ann, "annotations")

nt = show_schema(F_NT).to_pandas()
describe_small(nt, "neurotransmitters")

# 2) Big edge table: schema + a peek only
w = show_schema(F_W)
print("\n---- weights: first rows")
print(w.slice(0, 5).to_pandas().to_string())

# 3) Keep only edges whose BOTH ends are annotated bodies (drops unnamed fragments)
id_col = next((c for c in ("bodyId", "body", "body_id") if c in ann.columns), None)
pre_col = next((c for c in ("body_pre", "bodyId_pre", "pre") if c in w.column_names), None)
post_col = next((c for c in ("body_post", "bodyId_post", "post") if c in w.column_names), None)

if None in (id_col, pre_col, post_col):
    print("\n!! Column names differ from the guesses; read the schemas above and edit "
          "id_col / pre_col / post_col.")
    sys.exit(0)

ids = pa.array(ann[id_col].unique())
mask = pc.and_(pc.is_in(w[pre_col], value_set=ids), pc.is_in(w[post_col], value_set=ids))
edges = w.filter(mask)

n_nodes = len(ids)
print(f"\nAnnotated bodies: {n_nodes:,}")
print(f"Edges among them: {edges.num_rows:,} of {w.num_rows:,} total")
print(f"Density: {edges.num_rows / n_nodes**2:.2e}")

out = OUT / "edges_annotated.parquet"
edges.to_pandas().to_parquet(out, index=False)
print(f"Saved -> {out}")