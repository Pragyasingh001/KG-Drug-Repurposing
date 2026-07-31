import csv
import io
import os
import pickle

import pandas as pd
import torch
from pykeen.triples import TriplesFactory


TOP_K = 20

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model_full")
DATASET_PATH = os.path.join(BASE_DIR, "kg_filtered.csv")
RESULTS_CSV = os.path.join(BASE_DIR, "disease_to_new_drug_predictions.csv")

RELATION = "off-label use_inv"


# ── Load trained model ────────────────────────────────────────────────────────
print("Loading trained RotatE model...")


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(
                io.BytesIO(b),
                map_location="cpu",
                weights_only=False,
            )
        return super().find_class(module, name)


model_path = os.path.join(MODEL_DIR, "trained_model.pkl")
training_triples_path = os.path.join(MODEL_DIR, "training_triples")

if not os.path.isfile(model_path):
    raise FileNotFoundError(f"Model not found: {model_path}")

if not os.path.isdir(training_triples_path):
    raise FileNotFoundError(
        f"Training triples folder not found: {training_triples_path}"
    )

with open(model_path, "rb") as file:
    model = CPUUnpickler(file).load()

model = model.to("cpu")
model.eval()

factory = TriplesFactory.from_path_binary(training_triples_path)
entity_to_id = factory.entity_to_id
relation_to_id = factory.relation_to_id

if RELATION not in relation_to_id:
    raise ValueError(
        f"Relation '{RELATION}' is missing from the model.\n"
        f"Available relations: {sorted(relation_to_id)}"
    )


# ── Load forward PrimeKG data ─────────────────────────────────────────────────
print("Loading PrimeKG dataset...")

if not os.path.isfile(DATASET_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

df = pd.read_csv(DATASET_PATH, low_memory=False)

required_columns = {
    "x_name",
    "x_type",
    "display_relation",
    "y_name",
    "y_type",
}

missing = required_columns - set(df.columns)
if missing:
    raise ValueError(f"Missing CSV columns: {sorted(missing)}")


# Clean once for reliable matching
for column in ["x_name", "x_type", "display_relation", "y_name", "y_type"]:
    df[column] = df[column].fillna("").astype(str).str.strip()

df["x_type_norm"] = df["x_type"].str.casefold()
df["y_type_norm"] = df["y_type"].str.casefold()
df["relation_norm"] = df["display_relation"].str.casefold()


# ── Entity lists from both sides ──────────────────────────────────────────────
def collect_entities(entity_type):
    entity_type = entity_type.casefold()

    x_names = df.loc[df["x_type_norm"] == entity_type, "x_name"]
    y_names = df.loc[df["y_type_norm"] == entity_type, "y_name"]

    names = pd.concat([x_names, y_names], ignore_index=True)
    names = names[names != ""].drop_duplicates()

    return sorted(name for name in names if name in entity_to_id)


all_drugs = collect_entities("drug")
all_diseases = collect_entities("disease")

if not all_drugs:
    raise ValueError("No Drug entities found in both dataset and model.")

if not all_diseases:
    raise ValueError("No Disease entities found in both dataset and model.")

drug_name_set = set(all_drugs)
disease_name_set = set(all_diseases)

print(f"Drugs available:    {len(all_drugs)}")
print(f"Diseases available: {len(all_diseases)}")


# ── Build ALL existing direct Drug–Disease pairs ──────────────────────────────
# This intentionally removes pairs already connected by ANY direct relation:
# indication, off-label use, contraindication, or any other Drug→Disease relation.
forward_drug_disease = df[
    (df["x_type_norm"] == "drug")
    & (df["y_type_norm"] == "disease")
]

existing_direct_pairs = set(
    zip(
        forward_drug_disease["x_name"],
        forward_drug_disease["y_name"],
    )
)

# Defensive support in case the CSV also contains reverse Disease→Drug rows.
reverse_disease_drug = df[
    (df["x_type_norm"] == "disease")
    & (df["y_type_norm"] == "drug")
]

existing_direct_pairs.update(
    zip(
        reverse_disease_drug["y_name"],  # drug
        reverse_disease_drug["x_name"],  # disease
    )
)

print(f"Existing direct Drug-Disease pairs: {len(existing_direct_pairs)}")


# ── Model tensors ─────────────────────────────────────────────────────────────
drug_ids_tensor = torch.tensor(
    [entity_to_id[drug] for drug in all_drugs],
    dtype=torch.long,
)

relation_id = relation_to_id[RELATION]


def resolve_disease_name(user_input):
    user_input = user_input.strip()

    if user_input in disease_name_set:
        return user_input

    folded = user_input.casefold()
    exact_matches = [
        disease
        for disease in all_diseases
        if disease.casefold() == folded
    ]

    return exact_matches[0] if len(exact_matches) == 1 else None


def score_all_drugs(disease_name):
    """Return every drug ranked by the model before any filtering."""

    disease_id = entity_to_id[disease_name]
    count = len(drug_ids_tensor)

    heads = torch.full((count,), disease_id, dtype=torch.long)
    relations = torch.full((count,), relation_id, dtype=torch.long)

    triples = torch.stack(
        [heads, relations, drug_ids_tensor],
        dim=1,
    )

    with torch.no_grad():
        scores = model.score_hrt(triples).view(-1).cpu().numpy()

    sorted_indices = scores.argsort()[::-1]

    results = []
    for raw_rank, index in enumerate(sorted_indices, start=1):
        results.append(
            {
                "drug": all_drugs[index],
                "score": float(scores[index]),
                "raw_rank": raw_rank,
            }
        )

    return results


def get_top_new_drugs(disease_name):
    """
    Filter out every drug already directly connected to the disease,
    then return the Top-K genuinely missing Drug-Disease pairs.
    """

    ranked = score_all_drugs(disease_name)
    predictions = []

    for item in ranked:
        drug = item["drug"]

        # Remove any already-known direct Drug-Disease connection.
        if (drug, disease_name) in existing_direct_pairs:
            continue

        predicted_rank = len(predictions) + 1

        predictions.append(
            {
                "drug": drug,
                "score": item["score"],
                "raw_rank": item["raw_rank"],
                "predicted_rank": predicted_rank,
            }
        )

        if len(predictions) == TOP_K:
            break

    return predictions


# ── CSV setup ─────────────────────────────────────────────────────────────────
file_exists = os.path.exists(RESULTS_CSV)

csvfile = open(
    RESULTS_CSV,
    "a",
    newline="",
    encoding="utf-8",
)

writer = csv.writer(csvfile)

if not file_exists or os.path.getsize(RESULTS_CSV) == 0:
    writer.writerow(
        ["disease", "relation"]
        + [f"rank_{i}" for i in range(1, TOP_K + 1)]
    )


# ── Interactive loop ──────────────────────────────────────────────────────────
print("\n" + "=" * 95)
print("Disease -> Top 20 NEW Drug Candidates")
print("Existing direct Drug-Disease pairs are removed, regardless of relation type.")
print("Raw rank = model rank before filtering")
print("Predicted rank = rank after filtering known direct links")
print("Type 'exit' to quit")
print("=" * 95)

while True:
    entered = input("\nEnter Disease name: ").strip()

    if entered.casefold() == "exit":
        break

    disease = resolve_disease_name(entered)

    if disease is None:
        print(f"\nDisease '{entered}' was not found.")

        suggestions = [
            disease_name
            for disease_name in all_diseases
            if entered.casefold() in disease_name.casefold()
        ][:10]

        if suggestions:
            print("Possible matches:")
            for suggestion in suggestions:
                print(f"  - {suggestion}")

        continue

    predictions = get_top_new_drugs(disease)

    print(
        f"\n[{disease}] -> {RELATION} -> "
        f"Top {TOP_K} missing Drug-Disease links\n"
    )

    rank_cells = []

    for item in predictions:
        print(
            f"predicted rank: {item['predicted_rank']:2} | "
            f"raw rank: {item['raw_rank']:4} | "
            f"{item['drug']:<42} | "
            f"score: {item['score']:.4f}"
        )

        rank_cells.append(
            f"{item['drug']} "
            f"(score: {item['score']:.4f}) "
            f"[raw_rank: {item['raw_rank']}] "
            f"[predicted_rank: {item['predicted_rank']}]"
        )

    while len(rank_cells) < TOP_K:
        rank_cells.append("")

    writer.writerow(
        [disease, RELATION] + rank_cells
    )
    csvfile.flush()

    print(
        f"\nOne row appended to "
        f"{os.path.basename(RESULTS_CSV)}"
    )
    print("=" * 95)

csvfile.close()
print(f"\nDone. Results saved to:\n{RESULTS_CSV}")