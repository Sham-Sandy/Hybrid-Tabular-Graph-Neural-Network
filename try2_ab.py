# ============================================================
# GLOBAL ABLATION STUDY — ALL IONS INCLUDED
# HTGNN + ENRICHED CHEMISTRY (19 TAB FEATURES)
# ============================================================

import os, random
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
OUT_DIR   = "GLOBAL_ABLATION_RESULTS"
os.makedirs(OUT_DIR, exist_ok=True)

ID_COL = "discharge_id"
FORMULA_COL = "discharge_formula"
TARGET = "average_voltage (V)"

SEED = 42
EPOCHS = 200
PATIENCE = 20
MIN_DELTA = 1e-4
BATCH_SIZE = 32
LR = 3e-4

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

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
# THEORY CAPACITY
# ============================================================

def compute_theory_capacity(formula):
    M = Composition(formula).weight
    return FARADAY / (3.6 * M)

# ============================================================
# ENRICHED DESCRIPTORS
# ============================================================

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

print("Loading dataset...")

df = pd.read_csv(CSV_FILE)
df = df.rename(columns={"capacity_grav (mAh/g)": "capacity_exp"})
df["capacity_theory"] = df[FORMULA_COL].apply(compute_theory_capacity)
df = df[(df[TARGET] >= 1.0) & (df[TARGET] <= 6.0)].reset_index(drop=True)

print("Total samples:", len(df))

cap_cal = Ridge(alpha=1.0)
cap_cal.fit(df[["capacity_theory"]], df["capacity_exp"])

# ============================================================
# BUILD SAMPLES
# ============================================================

print("Building samples...")

samples = []

for _, row in df.iterrows():

    sid = row[ID_COL]
    gpath = os.path.join(GRAPH_DIR, f"{sid}.pt")
    if not os.path.exists(gpath):
        continue

    g = torch.load(gpath)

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

    samples.append((g, x_tab, float(row[TARGET]), sid))

print("Usable samples:", len(samples))

# ============================================================
# SPLIT
# ============================================================

idx = np.arange(len(samples))
groups = np.array([s[3] for s in samples])

gss1 = GroupShuffleSplit(test_size=0.30, n_splits=1, random_state=SEED)
train_idx, temp_idx = next(gss1.split(idx, groups=groups))

gss2 = GroupShuffleSplit(test_size=0.50, n_splits=1, random_state=SEED)
val_sub, test_sub = next(gss2.split(temp_idx, groups=groups[temp_idx]))

val_idx  = temp_idx[val_sub]
test_idx = temp_idx[test_sub]

X_train = np.stack([samples[i][1] for i in train_idx])
scaler = StandardScaler().fit(X_train)

TAB_DIM = X_train.shape[1]
print("Tabular dimension:", TAB_DIM)

# ============================================================
# DATASET
# ============================================================

class GraphDataset(Dataset):
    def __init__(self, ids):
        self.ids = ids
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        g, x, y, _ = samples[self.ids[i]]
        g = g.clone()
        g.u = torch.tensor(scaler.transform(x.reshape(1,-1)),
                           dtype=torch.float32)
        g.y = torch.tensor(y, dtype=torch.float32)
        return g

def collate(batch):
    B = Batch.from_data_list(batch)
    B.u = torch.cat([b.u for b in batch], dim=0)
    B.y = torch.stack([b.y for b in batch])
    return B

# ============================================================
# MODEL VARIANTS
# ============================================================

class HTGNN(nn.Module):
    def __init__(self, d, use_tab=True, use_graph=True):
        super().__init__()
        self.use_tab = use_tab
        self.use_graph = use_graph

        self.convs = nn.ModuleList([
            TransformerConv(3,64,edge_dim=1,heads=2),
            TransformerConv(128,64,edge_dim=1,heads=2),
            TransformerConv(128,64,edge_dim=1,heads=2),
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(128) for _ in range(3)])

        if use_tab:
            self.tab = nn.Sequential(
                nn.Linear(d,128), nn.ReLU(),
                nn.Linear(128,128), nn.ReLU()
            )

        self.fuse = nn.Sequential(
            nn.Linear(256 if use_tab and use_graph else 128,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,1)
        )

    def forward(self,g):

        if self.use_graph:
            h = g.x
            for c,n in zip(self.convs,self.norms):
                h = torch.relu(n(c(h,g.edge_index,g.edge_attr)))
            hg = global_mean_pool(h,g.batch)
        else:
            hg = None

        if self.use_tab:
            ht = self.tab(g.u)
        else:
            ht = None

        if self.use_graph and self.use_tab:
            out = torch.cat([hg,ht],1)
        elif self.use_graph:
            out = hg
        else:
            out = ht

        return self.fuse(out).squeeze(-1)

# ============================================================
# TRAIN FUNCTION
# ============================================================

def train_and_eval(model_name, use_tab=True, use_graph=True):

    print("\n==============================")
    print("Training:", model_name)
    print("==============================")

    model = HTGNN(TAB_DIM, use_tab, use_graph).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.L1Loss()

    best = 1e9
    bad_epochs = 0

    for epoch in range(1, EPOCHS+1):

        model.train()
        for b in DataLoader(GraphDataset(train_idx), BATCH_SIZE,
                            shuffle=True, collate_fn=collate):
            b = b.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(b), b.y)
            loss.backward()
            opt.step()

        model.eval()
        pv, tv = [], []
        with torch.no_grad():
            for b in DataLoader(GraphDataset(val_idx), BATCH_SIZE,
                                shuffle=False, collate_fn=collate):
                b = b.to(DEVICE)
                pv.append(model(b).cpu().numpy())
                tv.append(b.y.cpu().numpy())

        mae = mean_absolute_error(np.concatenate(tv),
                                  np.concatenate(pv))

        print(f"{model_name} | Epoch {epoch:03d} | Val MAE {mae:.3f}")

        if mae < best - MIN_DELTA:
            best = mae
            bad_epochs = 0
            torch.save(model.state_dict(),
                       os.path.join(OUT_DIR,f"{model_name}.pt"))
        else:
            bad_epochs += 1

        if bad_epochs >= PATIENCE:
            print("Early stopping.")
            break

    # TEST
    model.load_state_dict(torch.load(
        os.path.join(OUT_DIR,f"{model_name}.pt")))
    model.eval()

    pred, true = [], []
    with torch.no_grad():
        for b in DataLoader(GraphDataset(test_idx), BATCH_SIZE,
                            shuffle=False, collate_fn=collate):
            b = b.to(DEVICE)
            pred.append(model(b).cpu().numpy())
            true.append(b.y.cpu().numpy())

    metrics = {
        "Model": model_name,
        "MAE": mean_absolute_error(np.concatenate(true),
                                   np.concatenate(pred)),
        "RMSE": np.sqrt(mean_squared_error(np.concatenate(true),
                                           np.concatenate(pred))),
        "R2": r2_score(np.concatenate(true),
                       np.concatenate(pred))
    }

    return metrics

# ============================================================
# RUN ABLATION
# ============================================================

results = []

results.append(train_and_eval("GraphOnly",
                               use_tab=False,
                               use_graph=True))

results.append(train_and_eval("TabularOnly",
                               use_tab=True,
                               use_graph=False))

results.append(train_and_eval("HybridFull",
                               use_tab=True,
                               use_graph=True))

results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(OUT_DIR,
                               "ablation_results.csv"),
                  index=False)

print("\n===== ABLATION RESULTS =====")
print(results_df)
