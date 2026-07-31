"""
BioLORD Embedding Script
Run: python Models/biolord.py

Saves:
  embedding_py/nodes_metadata.csv   (only if not already saved)
  embedding_py/biolord_embeddings.npy
"""

import os
import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# ── Settings ──────────────────────────────────────────────────────────────────
URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
USER     = os.getenv("NEO4J_USER",     "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD", "")

MODEL_NAME  = "FremyCompany/BioLORD-2023"
BATCH_SIZE  = 32
OUTPUT_DIR  = "embedding_py"
OUTPUT_FILE = f"{OUTPUT_DIR}/biolord_embeddings.npy"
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
    # BioLORD uses SentenceTransformer — easier, handles everything internally
    model = SentenceTransformer(MODEL_NAME)

    all_embeddings = []

    for start in range(0, len(names), BATCH_SIZE):
        batch = names[start : start + BATCH_SIZE]
        emb   = model.encode(
            batch,
            normalize_embeddings=True,  # normalizes automatically
            show_progress_bar=False
        )
        all_embeddings.append(emb)

        done = min(start + BATCH_SIZE, len(names))
        print(f"  Progress: {done}/{len(names)}", end="\r")

    print()
    return np.vstack(all_embeddings)

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n── BioLORD ──")

    print("Fetching nodes from Neo4j...")
    df = fetch_nodes()
    print(f"Total nodes: {len(df)}")

    if not os.path.exists(META_FILE):
        df.to_csv(META_FILE, index=True, index_label="row_index")
        print(f"Saved: {META_FILE}")
    else:
        print(f"Metadata already exists, skipping.")

    print("Generating embeddings...")
    embeddings = get_embeddings(df["name"].tolist())

    np.save(OUTPUT_FILE, embeddings)
    print(f"Saved: {OUTPUT_FILE}")
    print(f"Shape: {embeddings.shape}")
    print("Done!")
