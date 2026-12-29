---
noteId: "220d97e003ca11f2a348c5037093fbbe"
tags: []

---

# drosophila-connectome-esn

Echo State Networks (reservoir computing) built on the *Drosophila* male CNS connectome.

## Layout

- `Connectome_ESN/` — load the MaleCNS v1.0 flat connectome, build signed/annotated edge tables, and trace circuits (e.g. the giant fiber).
  - `step1.py`, `step2.py`, `step3.py`, `script.py` — processing pipeline
  - `trace_giant_fiber.ipynb` — giant fiber circuit exploration
- `Minimal_ESN/` — reference minimal ESN on Mackey-Glass data, by Mantas Lukoševičius (MIT, https://mantas.info/code/simple_esn/).

## Data

The data files are not tracked (the edge table alone is ~1 GB). Put the MaleCNS v1.0 flat-connectome files in `Connectome_ESN/data/raw/`:

- `body-annotations-male-cns-v1.0-minconf-0.5.feather`
- `body-neurotransmitters-male-cns-v1.0.feather`
- `connectome-weights-male-cns-v1.0-minconf-0.5.feather`

Intermediate outputs go to `Connectome_ESN/data/interim/`.

## Requirements

Python 3, `numpy`, `pandas`, `pyarrow`, `scipy`, `matplotlib`; `neuprint-python` for the notebook.
