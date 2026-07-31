"""
PrimeKG Batched Ingestion — Clean Drug-Disease-Gene Version

Pass 1: Load all unique Drug, Disease, Gene nodes
Pass 2: Load all edges grouped by relationship type
"""

import csv
import os
import time
from collections import defaultdict
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
USER = os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD")

CSV_FILE = "kg_filtered.csv"

BATCH_SIZE = 500
EDGE_BATCH = 100

TYPE_TO_LABEL = {
    "drug": "Drug",
    "disease": "Disease",
    "gene/protein": "Gene",
}


def get_label(raw: str):
    return TYPE_TO_LABEL.get(raw.strip().lower())


def to_rel_type(display: str) -> str:
    return display.strip().upper().replace(" ", "_").replace("/", "_").replace("-", "_")


# ─── Step 0: constraints ──────────────────────────────────────────────────────

def create_constraints(session):
    print("Creating constraints...")

    stmts = [
        "CREATE CONSTRAINT drug_id IF NOT EXISTS FOR (n:Drug) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT disease_id IF NOT EXISTS FOR (n:Disease) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT gene_id IF NOT EXISTS FOR (n:Gene) REQUIRE n.id IS UNIQUE",
    ]

    for s in stmts:
        session.run(s)

    print("  Done.\n")


# ─── Step 1: read CSV into memory ─────────────────────────────────────────────

def read_csv():
    print(f"Reading {CSV_FILE} into memory...")

    nodes_by_label = defaultdict(dict)
    edges_by_type = defaultdict(list)

    skipped = 0

    with open(CSV_FILE, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for i, row in enumerate(reader, 1):
            xl = get_label(row["x_type"])
            yl = get_label(row["y_type"])

            if xl is None or yl is None:
                skipped += 1
                continue

            rt = to_rel_type(row["display_relation"])

            nodes_by_label[xl][row["x_id"]] = {
                "id": row["x_id"],
                "name": row["x_name"],
                "source": row["x_source"],
            }

            nodes_by_label[yl][row["y_id"]] = {
                "id": row["y_id"],
                "name": row["y_name"],
                "source": row["y_source"],
            }

            edges_by_type[rt].append({
                "x_id": row["x_id"],
                "y_id": row["y_id"],
                "xl": xl,
                "yl": yl,
            })

            if i % 50000 == 0:
                print(f"  Read {i:,} rows...")

    total_nodes = sum(len(v) for v in nodes_by_label.values())
    total_edges = sum(len(v) for v in edges_by_type.values())

    print(f"  Unique nodes: {total_nodes:,} across {len(nodes_by_label)} labels")
    print(f"  Edges:        {total_edges:,} across {len(edges_by_type)} relationship types")
    print(f"  Skipped rows: {skipped:,}\n")

    return nodes_by_label, edges_by_type


# ─── Step 2: load nodes ───────────────────────────────────────────────────────

def load_nodes(session, nodes_by_label):
    print("Loading nodes...")

    t0 = time.time()
    total = 0

    for label, nodes_dict in nodes_by_label.items():
        rows = list(nodes_dict.values())
        print(f"  [{label}] {len(rows):,} nodes", end="", flush=True)

        for i in range(0, len(rows), BATCH_SIZE):
            batch = rows[i:i + BATCH_SIZE]

            session.run(
                f"""
                UNWIND $rows AS row
                MERGE (n:{label} {{id: row.id}})
                ON CREATE SET n.name = row.name, n.source = row.source
                """,
                rows=batch,
            )

            total += len(batch)

        print("  OK")

    print(f"  Nodes done: {total:,} in {time.time() - t0:.1f}s\n")


# ─── Step 3: load edges ───────────────────────────────────────────────────────

def load_edges(session, edges_by_type):
    print("Loading edges...")

    t0 = time.time()
    total = 0

    for rel_type, rows in edges_by_type.items():
        print(f"  [{rel_type}] {len(rows):,} edges", end="", flush=True)

        by_labels = defaultdict(list)

        for r in rows:
            by_labels[(r["xl"], r["yl"])].append(r)

        for (xl, yl), sub_rows in by_labels.items():
            for i in range(0, len(sub_rows), EDGE_BATCH):
                batch = sub_rows[i:i + EDGE_BATCH]

                session.run(
                    f"""
                    UNWIND $rows AS row
                    MATCH (x:{xl} {{id: row.x_id}})
                    MATCH (y:{yl} {{id: row.y_id}})
                    MERGE (x)-[:{rel_type}]->(y)
                    """,
                    rows=batch,
                )

                total += len(batch)

                if total % 5000 == 0:
                    print(".", end="", flush=True)

        print("  OK")

    print(f"  Edges done: {total:,} in {time.time() - t0:.1f}s\n")


# ─── Step 4: validate ─────────────────────────────────────────────────────────

def validate(session):
    print("─── Validation ───────────────────────────────────────")

    nc = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rc = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]

    print(f"  Total nodes:         {nc:,}")
    print(f"  Total relationships: {rc:,}")

    print("\n  Nodes by label:")
    for rec in session.run("""
        MATCH (n)
        RETURN labels(n)[0] AS label, count(n) AS count
        ORDER BY count DESC
    """):
        print(f"    {rec['label']}: {rec['count']:,}")

    print("\n  Relationships by type:")
    for rec in session.run("""
        MATCH ()-[r]->()
        RETURN type(r) AS relation, count(r) AS count
        ORDER BY count DESC
    """):
        print(f"    {rec['relation']}: {rec['count']:,}")

    print("\n  Milestone query:")
    results = session.run("""
        MATCH (d:Drug)-[:INDICATION]->(dis:Disease)
        RETURN d.name AS drug, dis.name AS disease
        LIMIT 5
    """).data()

    if results:
        for r in results:
            print(f"    {r['drug']} --> {r['disease']}")
        print("  >> Week 1 Milestone PASSED!")
    else:
        print("  WARNING: No Drug → INDICATION → Disease results found.")

    print("──────────────────────────────────────────────────────")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    t_start = time.time()

    print(f"Connecting to {URI}...")

    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    driver.verify_connectivity()

    nodes_by_label, edges_by_type = read_csv()

    with driver.session() as session:
        create_constraints(session)
        load_nodes(session, nodes_by_label)
        load_edges(session, edges_by_type)
        validate(session)

    driver.close()

    print(f"\nTotal time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()