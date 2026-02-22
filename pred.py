import torch
import json
import joblib
import numpy as np

from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import TransformerConv, global_mean_pool

from pymatgen.core import Structure, Composition
from mendeleev import element

# ================= CONFIG =================

MODEL_DIR = "Jesus_oxidation"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CUTOFF = 4.5  # MUST match training

# ================= CHEMISTRY SETS =================

TRANSITION_METALS = set(range(21,31)) | set(range(39,49)) | set(range(72,81))
ANIONS = {8,9,16,17,34,35}
FARADAY = 96485  # C/mol

# ================= SAFE FLOAT =================

def safe_float(v, default=0.0):
    try:
        if v is None:
            return default
        if callable(v):
            v = v()
        return float(v)
    except Exception:
        return default

# ================= HTGNN MODEL (IDENTICAL TO TRAINING) =================

class HTGNN(nn.Module):
    def __init__(self, d):
        super().__init__()

        self.convs = nn.ModuleList([
            TransformerConv(3, 64, edge_dim=1, heads=2),
            TransformerConv(128, 64, edge_dim=1, heads=2),
            TransformerConv(128, 64, edge_dim=1, heads=2),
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
        for conv, norm in zip(self.convs, self.norms):
            h = torch.relu(norm(conv(h, g.edge_index, g.edge_attr)))

        hg = global_mean_pool(h, g.batch)
        ht = self.tab(g.u)

        return self.fuse(torch.cat([hg, ht], dim=1)).squeeze(-1)

# ================= LOAD TRAINED ARTIFACTS =================

model = HTGNN(d=6).to(DEVICE)
model.load_state_dict(
    torch.load(f"{MODEL_DIR}/htgnn.pt", map_location=DEVICE)
)
model.eval()

scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
cap_cal = joblib.load(f"{MODEL_DIR}/capacity_cal_surr.pkl")

with open(f"{MODEL_DIR}/tabular_schema.json") as f:
    TABULAR_SCHEMA = json.load(f)

metrics = np.loadtxt(
    f"{MODEL_DIR}/metrics.csv",
    delimiter=",",
    skiprows=1
)
MAE = float(metrics[0])

# ================= THEORY CAPACITY =================

def theory_capacity(formula, n_electrons=1):
    M = Composition(formula).weight
    return (n_electrons * FARADAY) / (3.6 * M)

# ================= STRUCTURE → GRAPH (OXIDATION AWARE) =================

def structure_to_graph_oxidation(structure):

    try:
        structure = structure.copy()
        structure.add_oxidation_state_by_guess()
        ox_ok = True
    except Exception:
        ox_ok = False

    x = []
    for site in structure:
        el = element(site.specie.symbol)
        Z = el.atomic_number
        chi = safe_float(el.en_pauling)
        ox = safe_float(site.specie.oxi_state) if ox_ok else 0.0
        x.append([Z, chi, ox])

    x = torch.tensor(x, dtype=torch.float32)

    neighbors = structure.get_all_neighbors(CUTOFF)
    src, dst, attr = [], [], []

    for i, nbrs in enumerate(neighbors):
        for nbr in nbrs:
            src.append(i)
            dst.append(nbr.index)
            attr.append([nbr.nn_distance])

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr  = torch.tensor(attr, dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

# ================= PREDICTION FUNCTION =================

def predict_voltage(cif_path, discharge_formula):

    # ---- structure ----
    structure = Structure.from_file(cif_path)
    g = structure_to_graph_oxidation(structure).to(DEVICE)

    # ---- capacity surrogate ----
    cap_th = theory_capacity(discharge_formula)
    cap_surr = cap_cal.predict([[cap_th]])[0]

    # ---- redox features (IDENTICAL to training) ----
    Z = g.x[:,0].cpu().numpy()
    tm = np.isin(Z, list(TRANSITION_METALS))
    an = np.isin(Z, list(ANIONS))

    redox = np.array([
        tm.mean(),
        Z[tm].mean() if tm.any() else 0.0,
        an.mean(),
        Z.mean(),
        Z.std()
    ], dtype=np.float32)

    x_tab = np.concatenate([[cap_surr], redox]).reshape(1,-1)
    x_tab = scaler.transform(x_tab)

    g.u = torch.tensor(x_tab, dtype=torch.float32).to(DEVICE)

    B = Batch.from_data_list([g])

    with torch.no_grad():
        V = model(B).item()

    return V

# ================= USER RUN =================

if __name__ == "__main__":

    cif_path = input("Enter path to CIF file: ").strip()
    formula  = input("Enter discharge formula: ").strip()

    V = predict_voltage(cif_path, formula)

    print(f"\n🔋 Predicted average voltage = {V:.2f} ± {MAE:.2f} V")
