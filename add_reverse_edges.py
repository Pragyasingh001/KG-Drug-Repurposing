import pandas as pd
import os

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv("kg_filtered.csv", low_memory=False)
print(f"Original rows: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# ── Build reverse edges ───────────────────────────────────────────────────────
# For every row, swap x and y, and add _inv to display_relation
reverse_df = pd.DataFrame({
    "relation":          df["relation"].apply(lambda r: "_".join(r.split("_")[::-1])),  # drug_protein → protein_drug
    "display_relation":  df["display_relation"] + "_inv",  # e.g. indication_inv
    "x_index":           df["y_index"],
    "x_id":              df["y_id"],
    "x_type":            df["y_type"],
    "x_name":            df["y_name"],
    "x_source":          df["y_source"],
    "y_index":           df["x_index"],
    "y_id":              df["x_id"],
    "y_type":            df["x_type"],
    "y_name":            df["x_name"],
    "y_source":          df["x_source"],
})

print(f"\nReverse rows to add: {len(reverse_df)}")
print(f"\nNew relation types created:")
print(reverse_df["display_relation"].value_counts())

# ── Save reverse edges only (as requested) ────────────────────────────────────
os.makedirs("training_part", exist_ok=True)
reverse_df.to_csv("training_part/kg_reverse_edges.csv", index=False)

print(f"\n✅ Saved {len(reverse_df)} reverse edges → training_part/kg_reverse_edges.csv")
print("\nForward edges are already in kg_filtered.csv")
print("Both files together = your full dataset for training")
