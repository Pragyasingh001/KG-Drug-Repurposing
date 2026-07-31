import pandas as pd
import torch
import os
from pykeen.triples import TriplesFactory
from pykeen.models import RotatE
from pykeen.training import SLCWATrainingLoop
from pykeen.optimizers import Adam
import pickle

# ── CONFIG ────────────────────────────────────────────────────────────────────
SEED       = 123
EPOCHS     = 200
BATCH_SIZE = 512
EMB_DIM    = 128

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.join(BASE_DIR, "training_part")
MODEL_DIR    = os.path.join(BASE_DIR, "model_full")
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Load full dataset ─────────────────────────────────────────────────────────
print("Loading forward edges...")
forward_df = pd.read_csv(os.path.join(BASE_DIR, "kg_filtered.csv"), low_memory=False)

print("Loading reverse edges...")
reverse_df = pd.read_csv(os.path.join(TRAINING_DIR, "kg_reverse_edges.csv"), low_memory=False)

full_df = pd.concat([forward_df, reverse_df], ignore_index=True)
print(f"Total edges: {len(full_df)}")

# ── Build triples ─────────────────────────────────────────────────────────────
triples = full_df[["x_name", "display_relation", "y_name"]].values

factory = TriplesFactory.from_labeled_triples(
    triples=triples,
    create_inverse_triples=False,
)

print(f"Entities:  {factory.num_entities}")
print(f"Relations: {factory.num_relations}")

# ── Device ────────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Device: {device}")

# ── Set seed ──────────────────────────────────────────────────────────────────
torch.manual_seed(SEED)

# ── Build model ───────────────────────────────────────────────────────────────
print(f"\nBuilding RotatE model...")
model = RotatE(
    triples_factory=factory,
    embedding_dim=EMB_DIM,
).to(device)

# ── Optimizer ─────────────────────────────────────────────────────────────────
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# ── Training loop ─────────────────────────────────────────────────────────────
training_loop = SLCWATrainingLoop(
    model=model,
    triples_factory=factory,
    optimizer=optimizer,
)

print(f"Training RotatE on FULL dataset with seed={SEED}...")
training_loop.train(
    triples_factory=factory,
    num_epochs=EPOCHS,
    batch_size=BATCH_SIZE,
)

# ── Save model ────────────────────────────────────────────────────────────────
print("\nSaving model...")
with open(os.path.join(MODEL_DIR, "trained_model.pkl"), "wb") as f:
    pickle.dump(model, f)

factory.to_path_binary(os.path.join(MODEL_DIR, "training_triples"))

print(f"\n✅ Full model saved → model_full/")
print(f"Entities:  {factory.num_entities}")
print(f"Relations: {factory.num_relations}")
