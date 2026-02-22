# ============================================================
# ION-WISE METRICS FROM GLOBAL ENRICHED19 MODEL
# Uses trained model without retraining
# ============================================================

import os
import numpy as np
import pandas as pd
import torch, joblib

from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
from torch_geometric.nn import TransformerConv, global_mean_pool

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from pymatgen.core import Composition
from mendeleev import element

# ================= CONFIG =================

CSV_FILE  = "battery_insertion_exp.csv"
GRAPH_DIR = "graphs_oxidation"
MODEL_DIR = "Jesus_oxidation_enriched19"
MODEL_PATH = os.path.join(MODEL_DIR, "htgnn_enriched19.pt")

ID_COL = "discharge_id"
FORMULA_COL = "discharge_formula"
TARGET = "average_voltage (V)"
ION_COL = "working_ion"

SEED = 42
BATCH_SIZE = 32

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRANSITION_METALS = set(range(21,31)) | set(range(39,49)) | set(range(72,81))
ANIONS = {8,9,16,17,34,35}
FARADAY = 96485

# ============================================================
# FAST ELEMENT CACHE
# ============================================================

ELEMENT_CACHE = {}
for Z in range(1, 95):
    try:
        e = element(Z)
        ELEMENT_CACHE[e.symbol] = {
            "Z": e.atomic_number,
            "chi": e.en_pauling or 0,
            "radius": e.atomic_radius or 0,
            "IE": e.ionenergies.get(1, 0) if e.ionenergies else 0,
            "valence": e.nvalence() or 0,
            "mass": e.atomic_weight
        }
    except:
        pass

# ============================================================
# DESCRIPTORS
# ============================================================

def compute_theory_capacity(formula):
    M = Composition(formula).weight
    return FARADAY / (3.6 * M)

def composition_descriptors(formula):

    comp = Composition(formula)
    el_amt = comp.get_el_amt_dict()
    elements = list(el_amt.keys())
    amounts = np.array(list(el_amt.values()), dtype=float)
    fractions = amounts / amounts.sum()

    Z, chi, radius, IE, valence, mass = [], [], [], [], [], []

    for el in elements:
        props = ELEMENT_CACHE[el]
        Z.append(props["Z"])
        chi.append(props["chi"])
        radius.append(props["radius"])
        IE.append(props["IE"])
        valence.append(props["valence"])
        mass.append(props["mass"])

    Z = np.array(Z)
    chi = np.array(chi)
    radius = np.array(radius)
    IE = np.array(IE)
    valence = np.array(valence)
    mass = np.array(mass)

    def wmean(x): return np.sum(x * fractions)
    def wstd(x):  return np.sqrt(np.sum(fractions * (x - wmean(x))**2))

    chi_range = chi.max() - chi.min()
    radius_range = radius.max() - radius.min()
    tm_mask = np.isin(Z, list(TRANSITION_METALS))
    tm_fraction_comp = np.sum(fractions[tm_mask])
    tm_mean_chi = np.mean(chi[tm_mask]) if tm_mask.any() else 0

    return np.array([
        wmean(chi), wstd(chi),
        wmean(radius),
        wmean(IE),
        wmean(valence),
        wmean(mass),
        len(elements),
        tm_fraction_comp,
        chi_range,
        radius_range,
        wstd(valence),
        wstd(radius),
        tm_mean_chi
    ], dtype=np.float32)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(CSV_FILE)
df = df.rename(columns={"capacity_grav (mAh/g)": "capacity_exp"})
df["capacity_theory"] = df[FORMULA_COL].apply(compute_theory_capacity)
df = df[(df[TARGET] >= 1.0) & (df[TARGET] <= 6.0)].reset_index(drop=True)

# Capacity surrogate
cap_cal = joblib.load(os.path.join(MODEL_DIR, "capacity_cal_surr.pkl"))

# ============================================================
# BUILD SAMPLES (same as training)
# ============================================================

samples = []

for _, row in df.iterrows():

    sid = row[ID_COL]
    gpath = os.path.join(GRAPH_DIR, f"{sid}.pt")
    if not os.path.exists(gpath):
        continue

    g = torch.load(gpath, weights_only=False)

    Z_nodes = g.x[:,0].numpy()
    tm = np.isin(Z_nodes, list(TRANSITION_METALS))
    an = np.isin(Z_nodes, list(ANIONS))

    redox = np.array([
        tm.mean(),
        Z_nodes[tm].mean() if tm.any() else 0.0,
        an.mean(),
        Z_nodes.mean(),
        Z_nodes.std()
    ], dtype=np.float32)

    cap_surr = cap_cal.predict([[row["capacity_theory"]]])[0]
    comp_desc = composition_descriptors(row[FORMULA_COL])

    x_tab = np.concatenate([[cap_surr], redox, comp_desc])

    samples.append((g, x_tab, float(row[TARGET]), sid, row[ION_COL]))

print("Total usable samples:", len(samples))

# ============================================================
# SAME SPLIT
# ============================================================

idx = np.arange(len(samples))
groups = np.array([s[3] for s in samples])

gss1 = GroupShuffleSplit(test_size=0.30, n_splits=1, random_state=SEED)
train_idx, temp_idx = next(gss1.split(idx, groups=groups))

gss2 = GroupShuffleSplit(test_size=0.50, n_splits=1, random_state=SEED)
val_sub, test_sub = next(gss2.split(temp_idx, groups=groups[temp_idx]))
test_idx = temp_idx[test_sub]

# ============================================================
# SCALER
# ============================================================

scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

# ============================================================
# MODEL
# ============================================================

TAB_DIM = scaler.mean_.shape[0]

class HTGNN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.convs = nn.ModuleList([
            TransformerConv(3,64,edge_dim=1,heads=2),
            TransformerConv(128,64,edge_dim=1,heads=2),
            TransformerConv(128,64,edge_dim=1,heads=2),
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(128) for _ in range(3)])

        self.tab = nn.Sequential(
            nn.Linear(d,128), nn.ReLU(),
            nn.Linear(128,128), nn.ReLU()
        )

        self.fuse = nn.Sequential(
            nn.Linear(256,128), nn.ReLU(),
            nn.Linear(128,64), nn.ReLU(),
            nn.Linear(64,1)
        )

    def forward(self,g):
        h = g.x
        for c,n in zip(self.convs,self.norms):
            h = torch.relu(n(c(h,g.edge_index,g.edge_attr)))
        hg = global_mean_pool(h,g.batch)
        ht = self.tab(g.u)
        return self.fuse(torch.cat([hg,ht],1)).squeeze(-1)

model = HTGNN(TAB_DIM).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

# ============================================================
# EVALUATE TEST SET
# ============================================================

results = []

for i in test_idx:

    g, x, y, sid, ion = samples[i]

    g = g.clone()
    g.u = torch.tensor(
        scaler.transform(x.reshape(1,-1)),
        dtype=torch.float32
    )
    g = Batch.from_data_list([g]).to(DEVICE)

    with torch.no_grad():
        pred = model(g).cpu().item()

    results.append((ion, y, pred))

res_df = pd.DataFrame(results, columns=["Ion","True","Pred"])

# ---------------- GLOBAL METRICS ----------------

global_metrics = {
    "MAE":  mean_absolute_error(res_df["True"], res_df["Pred"]),
    "RMSE": np.sqrt(mean_squared_error(res_df["True"], res_df["Pred"])),
    "R2":   r2_score(res_df["True"], res_df["Pred"])
}

print("\nGLOBAL TEST METRICS")
print(global_metrics)

pd.DataFrame([global_metrics]).to_csv(
    os.path.join(MODEL_DIR,"global_metrics.csv"), index=False)

# ---------------- ION-WISE METRICS ----------------

ion_metrics = []

for ion, group in res_df.groupby("Ion"):
    ion_metrics.append({
        "Ion": ion,
        "Samples": len(group),
        "MAE": mean_absolute_error(group["True"], group["Pred"]),
        "RMSE": np.sqrt(mean_squared_error(group["True"], group["Pred"])),
        "R2": r2_score(group["True"], group["Pred"])
    })

ion_df = pd.DataFrame(ion_metrics).sort_values("MAE")
print("\nION-WISE METRICS")
print(ion_df)

ion_df.to_csv(os.path.join(MODEL_DIR,"ionwise_metrics.csv"), index=False)
