import os
import json
import pandas as pd
from mp_api.client import MPRester
from tqdm import tqdm
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# ================= CONFIG =================

API_KEY = "API_KEY"

OUT_CSV = "battery_insertion_all.csv"
OUT_STRUCTURES_JSON = "structures.json"

# ================= FETCH MPBE (ALL IONS) =================

print("Fetching ALL MPBE records via MPRester (paginated)...")

all_docs = []

with MPRester(API_KEY) as mpr:
    # NO working_ion filter = gets ALL ions (Li, Na, Mg, Ca, Zn, etc.)
    docs = mpr.insertion_electrodes.search(
        fields=[
            "battery_id", "battery_formula", "working_ion", "max_voltage_step",
            "average_voltage", "max_delta_volume", "capacity_grav", "capacity_vol",
            "energy_grav", "energy_vol", "stability_charge", "stability_discharge",
            "id_charge", "id_discharge", "formula_charge", "formula_discharge"
        ],
        num_chunks=100  # Covers ~20k total across all ions
    )
    all_docs = [doc.dict() for doc in docs]

print(f"\nTotal MPBE records retrieved: {len(all_docs)}")
print(f"Working ions found: {set(doc.get('working_ion') for doc in all_docs if doc.get('working_ion'))}")

# ================= STRUCTURE FETCH =================

print("\nFetching structures...")
with MPRester(API_KEY) as mpr:
    rows = []
    structures = {}

    for doc in tqdm(all_docs, desc="Processing entries"):
        discharge_id = doc.get("id_discharge")

        row = {
            "battery_id": doc.get("battery_id"),
            "battery_formula": doc.get("battery_formula"),
            "working_ion": doc.get("working_ion"),
            "max_voltage_step": doc.get("max_voltage_step"),
            "average_voltage": doc.get("average_voltage"),
            "max_delta_volume": doc.get("max_delta_volume"),
            "capacity_grav": doc.get("capacity_grav"),
            "capacity_vol": doc.get("capacity_vol"),
            "energy_grav": doc.get("energy_grav"),
            "energy_vol": doc.get("energy_vol"),
            "stability_charge": doc.get("stability_charge"),
            "stability_discharge": doc.get("stability_discharge"),
            "charge_id": doc.get("id_charge"),
            "discharge_id": discharge_id,
            "charge_formula": doc.get("formula_charge"),
            "discharge_formula": doc.get("formula_discharge"),
        }

        # ---- fetch structure safely ----
        if discharge_id:
            try:
                structure = mpr.get_structure_by_material_id(discharge_id)

                lat = structure.lattice
                sga = SpacegroupAnalyzer(structure, symprec=0.1)

                row.update({
                    "lattice_a": lat.a,
                    "lattice_b": lat.b,
                    "lattice_c": lat.c,
                    "lattice_alpha": lat.alpha,
                    "lattice_beta": lat.beta,
                    "lattice_gamma": lat.gamma,
                    "spacegroup_symbol": sga.get_space_group_symbol(),
                    "spacegroup_number": sga.get_space_group_number(),
                })

                structures[discharge_id] = structure.as_dict()

            except Exception as e:
                print(f"Structure fetch failed for {discharge_id}: {str(e)[:50]}")
                pass

        rows.append(row)

# ================= SAVE =================

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)

with open(OUT_STRUCTURES_JSON, "w") as f:
    json.dump(structures, f, indent=2)

print("\n================ SUCCESS ================")
print("Saved CSV        :", OUT_CSV)
print("Rows in CSV      :", len(df))
print("Saved structures :", len(structures))
print("Structures file  :", OUT_STRUCTURES_JSON)
print("\nIon breakdown:")
print(df['working_ion'].value_counts().head())
print(df.head())

# ================= CONFIG =================

import json
import pandas as pd
from pymatgen.core import Structure


RAW_CSV = "battery_insertion.csv"
STRUCTURES_JSON = "structures.json"
OUT_CSV = "battery_insertion_curated.csv"

ID_COL = "discharge_id"
TARGET_COL = "average_voltage"

V_MIN, V_MAX = 1.0, 6.0

# ================= LOAD RAW DATA =================

df = pd.read_csv(RAW_CSV)
n_raw = len(df)

print(f"Loaded raw dataset with {n_raw} entries")

# ================= LOAD STRUCTURES =================

with open(STRUCTURES_JSON, "r") as f:
    structures = json.load(f)

print(f"Loaded {len(structures)} structures")

# ================= FILTER 1: VALID STRUCTURES =================

def has_valid_structure(mid):
    """
    Returns True if a valid, loadable crystal structure exists
    in structures.json for the given material id.
    """
    try:
        if pd.isna(mid):
            return False
        mid = str(mid)
        if mid not in structures:
            return False
        Structure.from_dict(structures[mid])
        return True
    except Exception:
        return False

print("Filtering entries with missing or invalid structures...")

mask_structure = df[ID_COL].apply(has_valid_structure)
df = df[mask_structure].reset_index(drop=True)

n_struct = len(df)
print(f"Remaining after structure filtering: {n_struct}")

# == FILTER 2: PHYSICALLY MEANINGFUL VOLTAGE RANGE ===

print("Filtering entries with average voltage outside 1–6 V...")

df = df[
    (df[TARGET_COL] >= V_MIN) &
    (df[TARGET_COL] <= V_MAX)
].reset_index(drop=True)

n_final = len(df)
print(f"Remaining after voltage filtering: {n_final}")

# ================= SAVE CURATED DATASET =================

df.to_csv(OUT_CSV, index=False)

print("\n================ SUMMARY ================")
print(f"Raw entries        : {n_raw}")
print(f"After structure QC : {n_struct}")
print(f"Final curated set  : {n_final}")
print(f"Saved to           : {OUT_CSV}")
print("Filtering entries with average voltage outside 1–6 V...")

df = df[
    (df[TARGET_COL] >= V_MIN) &
    (df[TARGET_COL] <= V_MAX)
].reset_index(drop=True)

n_final = len(df)
print(f"Remaining after voltage filtering: {n_final}")

# ================= SAVE CURATED DATASET =================

df.to_csv(OUT_CSV, index=False)

print("\n================ SUMMARY ================")
print(f"Raw entries        : {n_raw}")
print(f"After structure QC : {n_struct}")
print(f"Final curated set  : {n_final}")
print(f"Saved to           : {OUT_CSV}")
