"""
query_encoders.py

Run: python query_encoders.py

- Asks you: Drug / Disease / Gene
- Asks you to enter a query
- Runs all 6 encoders
- Saves top 10 results per encoder into embedding_py/results.csv
- Keeps asking until you quit
"""

import os
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ── Paths ─────────────────────────────────────────────────────────────────────
EMBEDDING_DIR = "embedding_py"
META_FILE     = f"{EMBEDDING_DIR}/nodes_metadata.csv"
RESULTS_FILE  = f"{EMBEDDING_DIR}/results.csv"
TOP_K         = 10

# ── Encoder definitions ───────────────────────────────────────────────────────
ENCODERS = [
    {"name": "SapBERT",     "type": "hf", "model_id": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext", "file": f"{EMBEDDING_DIR}/sapbert_embeddings.npy"},
    {"name": "BioLORD",     "type": "st", "model_id": "FremyCompany/BioLORD-2023",                     "file": f"{EMBEDDING_DIR}/biolord_embeddings.npy"},
    {"name": "CODER",       "type": "hf", "model_id": "GanjinZero/coder_eng",                          "file": f"{EMBEDDING_DIR}/coder_embeddings.npy"},
    {"name": "BioBERT",     "type": "hf", "model_id": "dmis-lab/biobert-base-cased-v1.2",              "file": f"{EMBEDDING_DIR}/biobert_embeddings.npy"},
    {"name": "BiomedBERT",  "type": "hf", "model_id": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext", "file": f"{EMBEDDING_DIR}/biomedbert_embeddings.npy"},
    {"name": "BioLinkBERT", "type": "hf", "model_id": "michiyasunaga/BioLinkBERT-base",               "file": f"{EMBEDDING_DIR}/biolinkbert_embeddings.npy"},
]

# ── Load metadata once ────────────────────────────────────────────────────────
print("\nLoading node metadata...")
meta = pd.read_csv(META_FILE, index_col="row_index")
print(f"Total nodes loaded: {len(meta)}")

# ── Load all encoder models once (at startup) ─────────────────────────────────
print("Loading all encoder models (this takes 1-2 minutes)...")
loaded_models = {}
for enc in ENCODERS:
    print(f"  Loading {enc['name']}...")
    if enc["type"] == "hf":
        tokenizer = AutoTokenizer.from_pretrained(enc["model_id"])
        model     = AutoModel.from_pretrained(enc["model_id"])
        model.eval()
        loaded_models[enc["name"]] = {"type": "hf", "tokenizer": tokenizer, "model": model}
    else:
        model = SentenceTransformer(enc["model_id"])
        loaded_models[enc["name"]] = {"type": "st", "model": model}

print("All models loaded!\n")

# ── Load all embeddings once ──────────────────────────────────────────────────
print("Loading all embeddings from disk...")
loaded_embeddings = {}
for enc in ENCODERS:
    loaded_embeddings[enc["name"]] = np.load(enc["file"])
    print(f"  {enc['name']}: {loaded_embeddings[enc['name']].shape}")
print("All embeddings loaded!\n")


# ── Function: embed a single query ────────────────────────────────────────────
def embed_query(query_text, encoder_name):
    enc = loaded_models[encoder_name]

    if enc["type"] == "hf":
        inputs = enc["tokenizer"](
            query_text,
            return_tensors="pt",
            truncation=True,
            max_length=64,
            padding=True
        )
        with torch.no_grad():
            output = enc["model"](**inputs)
        emb = output.last_hidden_state[:, 0, :]
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb.cpu().numpy()

    else:  # sentence transformer
        emb = enc["model"].encode(
            [query_text],
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return emb


# ── Function: search top K nodes ─────────────────────────────────────────────
def search(query_text, node_type, encoder_name):
    # Filter metadata to only the selected node type
    filtered_meta = meta[meta["node_type"] == node_type].copy()
    filtered_indices = filtered_meta.index.tolist()

    # Get embeddings for only those rows
    all_emb = loaded_embeddings[encoder_name]
    filtered_emb = all_emb[filtered_indices]

    # Embed the query
    query_emb = embed_query(query_text, encoder_name)

    # Cosine similarity
    scores = cosine_similarity(query_emb, filtered_emb)[0]

    # Top K indices
    top_k_positions = np.argsort(scores)[::-1][:TOP_K]

    # Build results dictionary: {rank: (name, score)}
    results = {}
    for rank, pos in enumerate(top_k_positions, start=1):
        node_name  = filtered_meta.iloc[pos]["name"]
        node_score = round(float(scores[pos]), 4)
        results[rank] = (node_name, node_score)

    return results


# ── Function: save one row to CSV ─────────────────────────────────────────────
def save_row(query, node_type, encoder_name, results):
    row = {
        "query":     query,
        "node_type": node_type,
        "encoder":   encoder_name,
        "results":   json.dumps(results)   # store dict as JSON string
    }
    df_row = pd.DataFrame([row])

    # Append to CSV (create if not exists)
    if os.path.exists(RESULTS_FILE):
        df_row.to_csv(RESULTS_FILE, mode="a", header=False, index=False)
    else:
        df_row.to_csv(RESULTS_FILE, mode="w", header=True, index=False)


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    print("=" * 50)
    print("  Encoder Query Tool")
    print("=" * 50)

    while True:

        # Step 1: Choose node type
        print("\nWhat type are you searching?")
        print("  1 → Disease")
        print("  2 → Drug")
        print("  3 → Gene")
        print("  Q → Quit")
        choice = input("Enter 1 / 2 / 3 / Q: ").strip().upper()

        if choice == "Q":
            print("Exiting. Results saved in:", RESULTS_FILE)
            break
        elif choice == "1":
            node_type = "Disease"
        elif choice == "2":
            node_type = "Drug"
        elif choice == "3":
            node_type = "Gene"
        else:
            print("Invalid choice. Try again.")
            continue

        # Step 2: Keep asking for queries of this type
        print(f"\nNode type selected: {node_type}")
        print("Type your query and press Enter.")
        print("Press Enter with no text to change type. Q to quit.\n")

        while True:
            query = input(f"  Enter {node_type} query: ").strip()

            if query.upper() == "Q":
                print("Exiting. Results saved in:", RESULTS_FILE)
                return

            if query == "":
                # Go back to type selection
                break

            # Step 3: Run all 6 encoders
            print(f"  Running all encoders for '{query}'...")
            for enc in ENCODERS:
                results = search(query, node_type, enc["name"])
                save_row(query, node_type, enc["name"], results)
                print(f"    {enc['name']} → top 1: {results[1][0]} ({results[1][1]})")

            print(f"  Saved to {RESULTS_FILE}\n")


if __name__ == "__main__":
    main()
