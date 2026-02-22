# ============================================================
# HTGNN — ION-WISE TEST METRICS + PREDICTIONS (FINAL)
# ============================================================

import os, json
import numpy as np
import pandas as pd
import torch, joblib

from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
from torch_geometric.nn import TransformerConv, global_mean_pool

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pymatgen.core import Composition

# ================= CONFIG =================

CSV_FILE  = "battery_insertion_exp.csv"
GRAPH_DIR = "graphs_oxidation"
OUT_DIR   = "Jesus_oxidation"

ID_COL = "discharge_id"
FORMULA_COL = "discharge_formula"
TARGET = "average_voltage (V)"

BATCH_SIZE = 32
SEED = 42

ION_LIST = ["Li", "Na", "Mg", "Ca", "K", "Zn"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= LOAD ARTIFACTS =================

scaler = joblib.load(f"{OUT_DIR}/scaler.pkl")
cap_cal = joblib.load(f"{OUT_DIR}/capacity_cal_surr.pkl")

with open(f"{OUT_DIR}/tabular_schema.json") as f:
    TABULAR_SCHEMA = json.load(f)

# ================= LOAD DATA =================

df = pd.read_csv(CSV_FILE)
df = df[(df[TARGET] >= 1.0) & (df[TARGET] <= 6.0)].reset_index(drop=True)

# ================= CHEMISTRY CONSTANTS =================

TRANSITION_METALS = set(range(21,31)) | set(range(39,49)) | set(range(72,81))
ANIONS = {8,9,16,17,34,35}
FARADAY = 96485

def compute_theory_capacity(formula, n_electrons=1):
    M = Composition(formula).weight
    return (n_electrons * FARADAY) / (3.6 * M)

df["capacity_theory"] = df[FORMULA_COL].apply(compute_theory_capacity)

# ================= BUILD SAMPLES =================

samples = []

for _, row in df.iterrows():
    sid = row[ID_COL]
    gpath = os.path.join(GRAPH_DIR, f"{sid}.pt")
    if not os.path.exists(gpath):
        continue

    g = torch.load(gpath, weights_only=False)

    Z = g.x[:, 0].numpy()
    tm = np.isin(Z, list(TRANSITION_METALS))
    an = np.isin(Z, list(ANIONS))

    redox = np.array([
        tm.mean(),
        Z[tm].mean() if tm.any() else 0.0,
        an.mean(),
        Z.mean(),
        Z.std()
    ], dtype=np.float32)

    cap_surr = cap_cal.predict([[row["capacity_theory"]]])[0]
    x_tab = np.concatenate([[cap_surr], redox])

    samples.append((g, x_tab, float(row[TARGET]), sid))

print("Usable samples:", len(samples))

# ================= SPLIT (IDENTICAL TO TRAINING) =================

idx = np.arange(len(samples))
groups = np.array([s[3] for s in samples])

gss1 = GroupShuffleSplit(test_size=0.30, n_splits=1, random_state=SEED)
_, temp_idx = next(gss1.split(idx, groups=groups))

gss2 = GroupShuffleSplit(test_size=0.50, n_splits=1, random_state=SEED)
_, test_sub = next(gss2.split(temp_idx, groups=groups[temp_idx]))

test_idx = temp_idx[test_sub]

# ================= ION LABEL PER SAMPLE =================

sample_ions = []

for _, _, _, sid in samples:
    comp = Composition(df.loc[df[ID_COL] == sid, FORMULA_COL].values[0])
    ion = None
    for el in ION_LIST:
        if el in comp:
            ion = el
            break
    sample_ions.append(ion)

sample_ions = np.array(sample_ions)

# ================= DATASET =================

class GraphDataset(Dataset):
    def __init__(self, ids):
        self.ids = ids
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        g, x, y, _ = samples[self.ids[i]]
        g = g.clone()
        g.u = torch.tensor(
            scaler.transform(x.reshape(1, -1)),
            dtype=torch.float32
        )
        g.y = torch.tensor(y, dtype=torch.float32)
        return g

def collate(batch):
    B = Batch.from_data_list(batch)
    B.u = torch.cat([b.u for b in batch], dim=0)
    B.y = torch.stack([b.y for b in batch])
    return B

# ================= HTGNN MODEL =================

class HTGNN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.convs = nn.ModuleList([
            TransformerConv(3, 64, heads=2, edge_dim=1),
            TransformerConv(128, 64, heads=2, edge_dim=1),
            TransformerConv(128, 64, heads=2, edge_dim=1),
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(128) for _ in range(3)])

        self.tab = nn.Sequential(
            nn.Linear(d, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU()
        )

        self.fuse = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, g):
        h = g.x
        for c, n in zip(self.convs, self.norms):
            h = torch.relu(n(c(h, g.edge_index, g.edge_attr)))
        hg = global_mean_pool(h, g.batch)
        ht = self.tab(g.u)
        return self.fuse(torch.cat([hg, ht], 1)).squeeze(-1)

# ================= LOAD MODEL =================

model = HTGNN(d=len(TABULAR_SCHEMA)).to(DEVICE)
model.load_state_dict(torch.load(f"{OUT_DIR}/htgnn.pt", map_location=DEVICE))
model.eval()

# ================= ION-WISE METRICS + SAVE PREDICTIONS =================

rows = []
ion_predictions = {}

for ion in ION_LIST:

    ion_ids = [i for i in test_idx if sample_ions[i] == ion]

    if len(ion_ids) < 5:
        continue

    loader = DataLoader(
        GraphDataset(ion_ids),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate
    )

    pred, true = [], []

    with torch.no_grad():
        for b in loader:
            b = b.to(DEVICE)
            pred.append(model(b).cpu().numpy())
            true.append(b.y.cpu().numpy())

    y_true = np.concatenate(true)
    y_pred = np.concatenate(pred)

    ion_predictions[ion] = (y_true, y_pred)

    rows.append({
        "model": "HTGNN",
        "ion": ion,
        "n_samples": len(y_true),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    })

# ================= SAVE =================

ionwise_df = pd.DataFrame(rows)
ionwise_df.to_csv(f"{OUT_DIR}/htgnn_metrics_ionwise.csv", index=False)

torch.save(
    ion_predictions,
    f"{OUT_DIR}/htgnn_ion_predictions.pkl"
)

print("\nSaved:")
print(" - htgnn_metrics_ionwise.csv")
print(" - htgnn_ion_predictions.pkl")
print(ionwise_df)
