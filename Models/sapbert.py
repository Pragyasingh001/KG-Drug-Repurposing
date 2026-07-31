"""
SapBERT Embedding Script
Run: python Models/sapbert.py

Saves:
  embedding_py/nodes_metadata.csv   (only if not already saved)
  embedding_py/sapbert_embeddings.npy
"""

import os
import numpy as np
import pandas as pd
import torch
from neo4j import GraphDatabase
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv

load_dotenv()

# ── Settings ──────────────────────────────────────────────────────────────────
URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
USER     = os.getenv("NEO4J_USER",     "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD", "")

MODEL_NAME  = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
BATCH_SIZE  = 32
OUTPUT_DIR  = "embedding_py"
OUTPUT_FILE = f"{OUTPUT_DIR}/sapbert_embeddings.npy"
META_FILE   = f"{OUTPUT_DIR}/nodes_metadata.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Step 1: Fetch all nodes from Neo4j ───────────────────────────────────────
def fetch_nodes():
    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    rows = []
    with driver.session() as session:
        for label in ["Drug", "Disease", "Gene"]:
            result = session.run(f"""
                MATCH (n:{label})
                WHERE n.name IS NOT NULL
                RETURN elementId(n) AS node_id,
                       n.name       AS name,
                       '{label}'    AS node_type
            """).data()
            rows.extend(result)
            print(f"  {label}: {len(result)} nodes")
    driver.close()
    return pd.DataFrame(rows)

# ── Step 2: Generate embeddings in batches ───────────────────────────────────
def get_embeddings(names):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()

    all_embeddings = []

    for start in range(0, len(names), BATCH_SIZE):
        batch  = names[start : start + BATCH_SIZE]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt"
        )
        with torch.no_grad():
            output = model(**inputs)

        # CLS token = first token of each sentence
        emb = output.last_hidden_state[:, 0, :]

        # Normalize so cosine similarity works correctly
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)

        all_embeddings.append(emb.cpu().numpy())

        done = min(start + BATCH_SIZE, len(names))
        print(f"  Progress: {done}/{len(names)}", end="\r")

    print()
    return np.vstack(all_embeddings)

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n── SapBERT ──")

    # Fetch nodes
    print("Fetching nodes from Neo4j...")
    df = fetch_nodes()
    print(f"Total nodes: {len(df)}")

    # Save metadata only once (shared by all encoders)
    if not os.path.exists(META_FILE):
        df.to_csv(META_FILE, index=True, index_label="row_index")
        print(f"Saved: {META_FILE}")
    else:
        print(f"Metadata already exists, skipping.")

    # Generate and save embeddings
    print("Generating embeddings...")
    embeddings = get_embeddings(df["name"].tolist())

    np.save(OUTPUT_FILE, embeddings)
    print(f"Saved: {OUTPUT_FILE}")
    print(f"Shape: {embeddings.shape}")   # should be (22742, 768)
    print("Done!")
