# ============================================================
# GNN BASELINES — STRUCTURE ONLY (GCN / SAGE / GAT / TGNN)
# ============================================================

import os, random
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
from torch_geometric.nn import (
    GCNConv, SAGEConv, GATConv, TransformerConv,
    global_mean_pool
)

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ================= CONFIG =================

CSV_FILE  = "battery_insertion_exp.csv"
GRAPH_DIR = "graphs_oxidation"
OUT_DIR   = "gnn_baselines"
os.makedirs(OUT_DIR, exist_ok=True)

ID_COL = "discharge_id"
TARGET = "average_voltage (V)"

SEED = 42
EPOCHS = 150
BATCH_SIZE = 32
LR = 3e-4

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= LOAD DATA =================

df = pd.read_csv(CSV_FILE)
df = df[(df[TARGET] >= 1.0) & (df[TARGET] <= 6.0)].reset_index(drop=True)

samples = []

for _, row in df.iterrows():
    sid = row[ID_COL]
    gpath = os.path.join(GRAPH_DIR, f"{sid}.pt")
    if not os.path.exists(gpath):
        continue

    g = torch.load(gpath, weights_only=False)
    samples.append((g, float(row[TARGET]), sid))

print("Usable samples:", len(samples))

# ================= SPLIT =================

idx = np.arange(len(samples))
groups = np.array([s[2] for s in samples])

gss1 = GroupShuffleSplit(test_size=0.30, n_splits=1, random_state=SEED)
train_idx, temp_idx = next(gss1.split(idx, groups=groups))

gss2 = GroupShuffleSplit(test_size=0.50, n_splits=1, random_state=SEED)
val_sub, test_sub = next(gss2.split(temp_idx, groups=groups[temp_idx]))

val_idx  = temp_idx[val_sub]
test_idx = temp_idx[test_sub]

# ================= DATASET =================

class GraphDataset(Dataset):
    def __init__(self, ids):
        self.ids = ids
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        g, y, _ = samples[self.ids[i]]
        g = g.clone()
        g.y = torch.tensor(y, dtype=torch.float32)
        return g

def collate(batch):
    B = Batch.from_data_list(batch)
    B.y = torch.stack([b.y for b in batch])
    return B

# ================= MODELS =================

class GNN(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

        if kind == "GCN":
            self.c1 = GCNConv(3, 64)
            self.c2 = GCNConv(64, 64)

        elif kind == "SAGE":
            self.c1 = SAGEConv(3, 64)
            self.c2 = SAGEConv(64, 64)

        elif kind == "GAT":
            self.c1 = GATConv(3, 64, heads=4, concat=True)
            self.c2 = GATConv(256, 64, heads=1, concat=False)

        elif kind == "TGNN":
            self.c1 = TransformerConv(3, 64, heads=2, edge_dim=1)
            self.c2 = TransformerConv(128, 64, heads=1, edge_dim=1)

        else:
            raise ValueError(f"Unknown model {kind}")

        self.lin = nn.Linear(64, 1)

    def forward(self, g):
        if self.kind == "TGNN":
            h = torch.relu(self.c1(g.x, g.edge_index, g.edge_attr))
            h = torch.relu(self.c2(h, g.edge_index, g.edge_attr))
        else:
            h = torch.relu(self.c1(g.x, g.edge_index))
            h = torch.relu(self.c2(h, g.edge_index))

        h = global_mean_pool(h, g.batch)
        return self.lin(h).squeeze(-1)

# ================= TRAIN / EVAL =================

def run(model_name):

    model = GNN(model_name).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.L1Loss()

    loaders = {
        "train": DataLoader(GraphDataset(train_idx), BATCH_SIZE, True, collate_fn=collate),
        "val":   DataLoader(GraphDataset(val_idx),   BATCH_SIZE, False, collate_fn=collate),
        "test":  DataLoader(GraphDataset(test_idx),  BATCH_SIZE, False, collate_fn=collate),
    }

    best = 1e9

    for _ in range(EPOCHS):
        model.train()
        for b in loaders["train"]:
            b = b.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(b), b.y)
            loss.backward()
            opt.step()

        model.eval()
        pv, tv = [], []
        with torch.no_grad():
            for b in loaders["val"]:
                b = b.to(DEVICE)
                pv.append(model(b).cpu().numpy())
                tv.append(b.y.cpu().numpy())

        mae = mean_absolute_error(np.concatenate(tv), np.concatenate(pv))
        if mae < best:
            best = mae
            torch.save(model.state_dict(), f"{OUT_DIR}/{model_name.lower()}.pt")

    # ===== FINAL METRICS =====

    model.load_state_dict(torch.load(f"{OUT_DIR}/{model_name.lower()}.pt"))
    model.eval()

    rows = []

    for split in ["train", "val", "test"]:
        pred, true = [], []
        with torch.no_grad():
            for b in loaders[split]:
                b = b.to(DEVICE)
                pred.append(model(b).cpu().numpy())
                true.append(b.y.cpu().numpy())

        y_true = np.concatenate(true)
        y_pred = np.concatenate(pred)

        rows.append({
            "model": model_name,
            "split": split,
            "MAE":  mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2":   r2_score(y_true, y_pred)
        })

    return rows

# ================= RUN ALL =================

all_metrics = []

for m in ["GCN", "SAGE", "GAT", "TGNN"]:
    print(f"\nRunning {m}")
    all_metrics.extend(run(m))

pd.DataFrame(all_metrics).to_csv(
    f"{OUT_DIR}/gnn_metrics_all.csv", index=False
)

print("\nSaved gnn_metrics_all.csv")
