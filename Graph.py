import os
import json
import torch
import numpy as np
import pandas as pd

from joblib import Parallel, delayed
from tqdm import tqdm

from pymatgen.core import Structure
from mendeleev import element
from torch_geometric.data import Data

# ================= CONFIG =================

CSV_FILE    = "battery_insertion_exp.csv"
STRUCT_JSON = "structures.json"
GRAPH_DIR   = "graphs_oxidation"     # NEW folder
ID_COL      = "discharge_id"

CUTOFF  = 4.5       # Å
N_JOBS  = 8         # adjust to CPU cores
VERBOSE = 0

os.makedirs(GRAPH_DIR, exist_ok=True)

# ================= SAFE HELPERS =================

def safe_float(v, default=0.0):
    try:
        if v is None:
            return default
        if callable(v):
            v = v()
        return float(v)
    except Exception:
        return default

def fallback_oxidation(el):
    try:
        if el.group_id is not None:
            return float(el.group_id)
    except Exception:
        pass
    return 0.0

# ================= CORE GRAPH BUILDER =================

def build_one_graph(sid, struct_dict):
    """
    Builds and saves one oxidation-aware graph.
    Returns True if successful, False otherwise.
    """

    out_path = os.path.join(GRAPH_DIR, f"{sid}.pt")

    try:
        structure = Structure.from_dict(struct_dict)

        # ---- oxidation states (ONCE per structure) ----
        try:
            structure.add_oxidation_state_by_guess()
            ox_states = [site.specie.oxi_state for site in structure]
            ox_ok = True
        except Exception:
            ox_ok = False

        # ---- node features ----
        x = []
        for i, site in enumerate(structure):
            el = element(site.specie.symbol)
            Z   = el.atomic_number
            chi = safe_float(el.en_pauling)

            if ox_ok:
                ox = safe_float(ox_states[i])
            else:
                ox = fallback_oxidation(el)

            x.append([Z, chi, ox])

        x = torch.tensor(x, dtype=torch.float32)

        # ---- fast neighbor search ----
        neighbors = structure.get_all_neighbors(CUTOFF)

        src, dst, attr = [], [], []
        for i, nbrs in enumerate(neighbors):
            for nbr in nbrs:
                src.append(i)
                dst.append(nbr.index)
                attr.append([nbr.nn_distance])

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr  = torch.tensor(attr, dtype=torch.float32)

        graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        torch.save(graph, out_path)

        return True

    except Exception as e:
        return False

# ================= MAIN =================

print("Loading CSV...")
df = pd.read_csv(CSV_FILE)
ids = df[ID_COL].astype(str).tolist()

print("Loading structures.json...")
with open(STRUCT_JSON, "r") as f:
    structures = json.load(f)

# filter IDs that actually have structures
valid_ids = [sid for sid in ids if sid in structures]

print(f"Total structures to process: {len(valid_ids)}")
print(f"Using {N_JOBS} parallel workers")

# ================= PARALLEL BUILD WITH ETA =================

results = Parallel(n_jobs=N_JOBS, verbose=VERBOSE)(
    delayed(build_one_graph)(sid, structures[sid])
    for sid in tqdm(valid_ids, desc="Building graphs", unit="graph")
)

built   = sum(results)
skipped = len(results) - built

# ================= SUMMARY =================

print("\n================ SUMMARY ================")
print(f"Graphs built   : {built}")
print(f"Graphs skipped : {skipped}")
print(f"Saved to       : {GRAPH_DIR}")
