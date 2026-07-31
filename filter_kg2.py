import csv
import time

INPUT_FILE = "kg.csv"
OUTPUT_FILE = "kg_filtered.csv"

# Keep only meaningful forward directions
def is_forward_relation(row):
    relation = row["relation"]
    x_type = row["x_type"]
    y_type = row["y_type"]
    display_relation = row["display_relation"]

    # Drug → Gene relationships
    if relation == "drug_protein":
        return x_type == "drug" and y_type == "gene/protein"

    # Disease → Gene relationship
    if relation == "disease_protein":
        return x_type == "disease" and y_type == "gene/protein"

    # Drug → Disease relationships
    if relation in {"indication", "contraindication", "off-label use"}:
        return x_type == "drug" and y_type == "disease"

    return False


print(f"Filtering {INPUT_FILE} → {OUTPUT_FILE}")
print("Keeping only forward relationships:\n")
print("Drug → Gene")
print("Disease → Gene")
print("Drug → Disease\n")

t0 = time.time()
kept = 0
total = 0
counts = {}

with open(INPUT_FILE, newline="", encoding="utf-8") as fin, \
     open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as fout:

    reader = csv.DictReader(fin)
    writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
    writer.writeheader()

    for row in reader:
        total += 1

        if is_forward_relation(row):
            writer.writerow(row)
            kept += 1

            rel_name = row["display_relation"]
            counts[rel_name] = counts.get(rel_name, 0) + 1

        if total % 1_000_000 == 0:
            print(f"  Scanned {total:,} rows, kept {kept:,}...")

elapsed = time.time() - t0

print(f"\nDone in {elapsed:.1f}s")
print(f"Total rows scanned: {total:,}")
print(f"Rows kept:          {kept:,}")

print("\nBreakdown by display relation:")
for rel, cnt in sorted(counts.items(), key=lambda x: -x[1]):
    print(f"  {rel:<20} {cnt:>8,}")