import io
import os
import pickle

import pandas as pd
import torch
from pykeen.triples import TriplesFactory


TOP_K = 20

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model_full")
FORWARD_DATASET_PATH = os.path.join(BASE_DIR, "kg_filtered.csv")
REVERSE_DATASET_PATH = os.path.join(
    BASE_DIR, "training_part", "kg_reverse_edges.csv"
)

# Same CSV name requested
RESULTS_CSV = os.path.join(
    BASE_DIR, "nove drug prediction with degree check.csv"
)

RELATION = "off-label use_inv"


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(
                io.BytesIO(b),
                map_location="cpu",
                weights_only=False,
            )
        return super().find_class(module, name)


print("Loading trained RotatE model...")

model_path = os.path.join(MODEL_DIR, "trained_model.pkl")
training_triples_path = os.path.join(MODEL_DIR, "training_triples")

with open(model_path, "rb") as file:
    model = CPUUnpickler(file).load()

model = model.to("cpu")
model.eval()

factory = TriplesFactory.from_path_binary(training_triples_path)
entity_to_id = factory.entity_to_id
relation_to_id = factory.relation_to_id

if RELATION not in relation_to_id:
    raise ValueError(f"Missing relation in model: {RELATION}")


print("Loading forward and reverse datasets...")

forward_df = pd.read_csv(FORWARD_DATASET_PATH, low_memory=False)
reverse_df = pd.read_csv(REVERSE_DATASET_PATH, low_memory=False)

for frame in [forward_df, reverse_df]:
    for column in ["x_name", "x_type", "display_relation", "y_name", "y_type"]:
        frame[column] = frame[column].fillna("").astype(str).str.strip()

    frame["x_type_norm"] = frame["x_type"].str.casefold()
    frame["y_type_norm"] = frame["y_type"].str.casefold()
    frame["relation_norm"] = frame["display_relation"].str.casefold()

full_training_df = pd.concat([forward_df, reverse_df], ignore_index=True)


def collect_entities(entity_type):
    entity_type = entity_type.casefold()

    x_names = full_training_df.loc[
        full_training_df["x_type_norm"] == entity_type, "x_name"
    ]
    y_names = full_training_df.loc[
        full_training_df["y_type_norm"] == entity_type, "y_name"
    ]

    names = pd.concat([x_names, y_names], ignore_index=True)
    names = names[names != ""].drop_duplicates()

    return sorted(name for name in names if name in entity_to_id)


all_drugs = collect_entities("drug")
all_diseases = collect_entities("disease")
disease_name_set = set(all_diseases)

print(f"Drugs available: {len(all_drugs)}")
print(f"Diseases available: {len(all_diseases)}")


# Remove already-known direct Drug-Disease pairs
forward_drug_disease = forward_df[
    (forward_df["x_type_norm"] == "drug")
    & (forward_df["y_type_norm"] == "disease")
]

existing_direct_pairs = set(
    zip(
        forward_drug_disease["x_name"],
        forward_drug_disease["y_name"],
    )
)


# MAIN DEGREE CHECK:
# Disease -> off-label use_inv -> Drug
inverse_rows = reverse_df[
    (reverse_df["x_type_norm"] == "disease")
    & (reverse_df["y_type_norm"] == "drug")
    & (reverse_df["relation_norm"] == RELATION.casefold())
]

inverse_offlabel_degree = (
    inverse_rows.groupby("y_name")
    .size()
    .reindex(all_drugs, fill_value=0)
    .astype(int)
    .to_dict()
)


# TOTAL DEGREE IN THE EXACT FULL TRAINING GRAPH
x_counts = full_training_df.loc[
    full_training_df["x_type_norm"] == "drug", "x_name"
].value_counts()

y_counts = full_training_df.loc[
    full_training_df["y_type_norm"] == "drug", "y_name"
].value_counts()

total_training_degree = {
    drug: int(x_counts.get(drug, 0) + y_counts.get(drug, 0))
    for drug in all_drugs
}


degree_df = pd.DataFrame({
    "drug": all_drugs,
    "inverse_offlabel_degree": [
        inverse_offlabel_degree[drug] for drug in all_drugs
    ],
    "total_training_degree": [
        total_training_degree[drug] for drug in all_drugs
    ],
})

degree_df["inverse_offlabel_degree_rank"] = (
    degree_df["inverse_offlabel_degree"]
    .rank(method="min", ascending=False)
    .astype(int)
)

degree_df["total_training_degree_rank"] = (
    degree_df["total_training_degree"]
    .rank(method="min", ascending=False)
    .astype(int)
)

degree_info = degree_df.set_index("drug").to_dict(orient="index")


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
    matches = [
        disease
        for disease in all_diseases
        if disease.casefold() == folded
    ]

    return matches[0] if len(matches) == 1 else None


def score_all_drugs(disease_name):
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
        drug = all_drugs[index]
        info = degree_info[drug]

        results.append({
            "drug": drug,
            "rotate_score": float(scores[index]),
            "raw_rotate_rank": raw_rank,
            "inverse_offlabel_degree": int(
                info["inverse_offlabel_degree"]
            ),
            "inverse_offlabel_degree_rank": int(
                info["inverse_offlabel_degree_rank"]
            ),
            "total_training_degree": int(
                info["total_training_degree"]
            ),
            "total_training_degree_rank": int(
                info["total_training_degree_rank"]
            ),
        })

    return results


def get_top_new_drugs(disease_name):
    predictions = []

    for item in score_all_drugs(disease_name):
        drug = item["drug"]

        if (drug, disease_name) in existing_direct_pairs:
            continue

        item = dict(item)
        item["predicted_rank_after_filtering"] = len(predictions) + 1
        predictions.append(item)

        if len(predictions) == TOP_K:
            break

    return predictions


print("\nDisease -> Top 20 NEW Drug Candidates")
print("Prediction relation: off-label use_inv")
print("Degree check: inverse off-label degree + total training degree")
print("Type 'exit' to quit")

while True:
    entered = input("\nEnter Disease name: ").strip()

    if entered.casefold() == "exit":
        break

    disease = resolve_disease_name(entered)

    if disease is None:
        print(f"Disease '{entered}' not found.")
        continue

    predictions = get_top_new_drugs(disease)

    rows = []

    for item in predictions:
        print(
            f"pred rank: {item['predicted_rank_after_filtering']:2} | "
            f"raw rank: {item['raw_rotate_rank']:4} | "
            f"{item['drug']:<38} | "
            f"score: {item['rotate_score']:.4f} | "
            f"inverse degree: {item['inverse_offlabel_degree']:3} | "
            f"inverse degree rank: "
            f"{item['inverse_offlabel_degree_rank']:4} | "
            f"total degree: {item['total_training_degree']:4}"
        )

        rows.append({
            "disease": disease,
            "relation": RELATION,
            "drug": item["drug"],
            "rotate_score": item["rotate_score"],
            "raw_rotate_rank": item["raw_rotate_rank"],
            "predicted_rank_after_filtering": (
                item["predicted_rank_after_filtering"]
            ),
            "inverse_offlabel_degree": (
                item["inverse_offlabel_degree"]
            ),
            "inverse_offlabel_degree_rank_all_drugs": (
                item["inverse_offlabel_degree_rank"]
            ),
            "total_training_degree": (
                item["total_training_degree"]
            ),
            "total_training_degree_rank_all_drugs": (
                item["total_training_degree_rank"]
            ),
        })

    output_df = pd.DataFrame(rows)

    file_exists = os.path.exists(RESULTS_CSV)

    output_df.to_csv(
        RESULTS_CSV,
        mode="a",
        header=(
            not file_exists
            or os.path.getsize(RESULTS_CSV) == 0
        ),
        index=False,
    )

    print(f"\nSaved to: {RESULTS_CSV}")

print(f"\nDone. Results saved to:\n{RESULTS_CSV}")