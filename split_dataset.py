import pandas as pd
from sklearn.model_selection import train_test_split
import os

# ── CONFIG — change seed each run ─────────────────────────────────────────────
SEED = 123   # Change to 7, 123, etc. for next runs

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.join(BASE_DIR, "training_part")
os.makedirs(TRAINING_DIR, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading forward edges...")
forward_df = pd.read_csv(os.path.join(BASE_DIR, "kg_filtered.csv"), low_memory=False)

print("Loading reverse edges...")
reverse_df = pd.read_csv(os.path.join(TRAINING_DIR, "kg_reverse_edges.csv"), low_memory=False)

print(f"Forward edges: {len(forward_df)}")
print(f"Reverse edges: {len(reverse_df)}")

# ── Separate Drug→Disease forward edges ───────────────────────────────────────
dd_rels = ["indication", "off-label use", "contraindication"]

drug_disease_fwd = forward_df[forward_df["display_relation"].isin(dd_rels)].copy()
other_fwd        = forward_df[~forward_df["display_relation"].isin(dd_rels)].copy()

# All reverse edges of non-drug-disease (100% to train)
dd_rels_inv  = ["indication_inv", "off-label use_inv", "contraindication_inv"]
other_rev    = reverse_df[~reverse_df["display_relation"].isin(dd_rels_inv)].copy()
dd_rev_all   = reverse_df[reverse_df["display_relation"].isin(dd_rels_inv)].copy()

print(f"\nDrug→Disease forward edges: {len(drug_disease_fwd)}")
print(f"Other forward edges:        {len(other_fwd)}")
print(f"Other reverse edges:        {len(other_rev)}")
print(f"Drug↔Disease reverse total: {len(dd_rev_all)}")

# ── Split ONLY forward Drug→Disease 80-20 ────────────────────────────────────
train_fwd, test_fwd = train_test_split(
    drug_disease_fwd,
    test_size=0.2,
    random_state=SEED,
    stratify=drug_disease_fwd["display_relation"]
)

print(f"\nDrug→Disease train forward (80%): {len(train_fwd)}")
print(f"Drug→Disease test  forward (20%): {len(test_fwd)}")

# ── Get reverse of ONLY train forward edges ───────────────────────────────────
# Match using x_id and y_id to find exact reverse pairs
inv_to_fwd = {
    "indication_inv": "indication",
    "off-label use_inv": "off-label use",
    "contraindication_inv": "contraindication"
}

train_fwd_keys = set(
    zip(train_fwd["x_id"], train_fwd["y_id"], train_fwd["display_relation"])
)

train_rev = dd_rev_all[
    dd_rev_all.apply(
        lambda row: (
            row["y_id"],
            row["x_id"],
            inv_to_fwd[row["display_relation"]]
        ) in train_fwd_keys,
        axis=1
    )
].copy()

print(f"Reverse of train forward edges kept: {len(train_rev)}")
print(f"Reverse of test  forward edges dropped: {len(dd_rev_all) - len(train_rev)}")

# ── Combine final train and test ──────────────────────────────────────────────
train_df = pd.concat([other_fwd, other_rev, train_fwd, train_rev], ignore_index=True)
test_df  = test_fwd.copy()

print(f"\nFinal TRAIN size: {len(train_df)}")
print(f"Final TEST  size: {len(test_df)}")

print("\nTrain relation breakdown:")
print(train_df["display_relation"].value_counts())

print("\nTest relation breakdown:")
print(test_df["display_relation"].value_counts())

# ── Save ──────────────────────────────────────────────────────────────────────
train_df.to_csv(os.path.join(TRAINING_DIR, "train.csv"), index=False)
test_df.to_csv(os.path.join(TRAINING_DIR,  "test.csv"),  index=False)

print(f"\n✅ Saved training_part/train.csv ({len(train_df)} rows)")
print(f"✅ Saved training_part/test.csv  ({len(test_df)} rows)")