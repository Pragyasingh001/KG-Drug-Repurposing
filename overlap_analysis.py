"""
overlap_analysis.py

Put this in: BTPSUMMER/
Run:         python overlap_analysis.py

Reads:   embedding_py/results.csv
Saves:   embedding_py/overlap_results.xlsx

Sheets in Excel:
  - Disease_Overlap
  - Drug_Overlap
  - Gene_Overlap
  - Overall_Overlap
  - Summary
"""

import json
import pandas as pd
import numpy as np

RESULTS_FILE = "embedding_py/results.csv"
OUTPUT_FILE  = "embedding_py/overlap_results.xlsx"

ENCODERS = ["SapBERT", "BioLORD", "CODER", "BioBERT", "BiomedBERT", "BioLinkBERT"]


# ── Load results.csv ──────────────────────────────────────────────────────────
def load_results():
    df = pd.read_csv(RESULTS_FILE)

    # Parse the results column from JSON string to dict
    def parse_results(raw):
        try:
            parsed = json.loads(raw)
            # Keys come as strings "1","2"... convert to int
            return {int(k): tuple(v) for k, v in parsed.items()}
        except:
            return {}

    df["results"] = df["results"].apply(parse_results)
    return df


# ── Get top 10 names for one row ──────────────────────────────────────────────
def get_top_names(results_dict):
    # Returns a set of node names from top 10
    return set(v[0] for v in results_dict.values())


# ── Calculate overlap between two encoders for a set of queries ───────────────
def calc_overlap(df_domain, enc_a, enc_b):
    """
    For each query, get top 10 names from enc_a and enc_b.
    Count how many names are in common.
    Average across all queries.
    """
    queries = df_domain["query"].unique()
    overlaps = []

    for query in queries:
        rows = df_domain[df_domain["query"] == query]

        row_a = rows[rows["encoder"] == enc_a]
        row_b = rows[rows["encoder"] == enc_b]

        # Skip if either encoder has no result for this query
        if row_a.empty or row_b.empty:
            continue

        names_a = get_top_names(row_a.iloc[0]["results"])
        names_b = get_top_names(row_b.iloc[0]["results"])

        if not names_a or not names_b:
            continue

        # Jaccard-style overlap: common / union
        common = len(names_a & names_b)
        overlap = common / 10  # out of top 10
        overlaps.append(overlap)

    if not overlaps:
        return 0.0
    return round(np.mean(overlaps), 4)


# ── Build overlap matrix for one domain ──────────────────────────────────────
def build_overlap_matrix(df_domain, domain_name):
    print(f"\nCalculating overlap for: {domain_name}")
    queries = df_domain["query"].unique()
    print(f"  Queries found: {list(queries)}")

    matrix = pd.DataFrame(index=ENCODERS, columns=ENCODERS, dtype=float)

    for enc_a in ENCODERS:
        for enc_b in ENCODERS:
            if enc_a == enc_b:
                matrix.loc[enc_a, enc_b] = 1.0
            else:
                score = calc_overlap(df_domain, enc_a, enc_b)
                matrix.loc[enc_a, enc_b] = score

    return matrix


# ── Build summary table ───────────────────────────────────────────────────────
def build_summary(matrices):
    """
    For each encoder, calculate its average overlap with all other encoders.
    Higher = more consistent with others = more trustworthy.
    """
    rows = []
    for enc in ENCODERS:
        scores = []
        for domain, matrix in matrices.items():
            for other in ENCODERS:
                if other != enc:
                    scores.append(matrix.loc[enc, other])
        avg = round(np.mean(scores), 4)
        rows.append({"Encoder": enc, "Average Overlap With Others": avg})

    summary = pd.DataFrame(rows)
    summary = summary.sort_values("Average Overlap With Others", ascending=False)
    summary["Rank"] = range(1, len(summary) + 1)
    summary = summary[["Rank", "Encoder", "Average Overlap With Others"]]
    return summary


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading results.csv...")
    df = load_results()
    print(f"Total rows loaded: {len(df)}")
    print(f"Node types found: {df['node_type'].unique()}")
    print(f"Encoders found:   {df['encoder'].unique()}")
    print(f"Queries found:    {df['query'].unique()}")

    # Split by domain
    df_disease = df[df["node_type"] == "Disease"]
    df_drug    = df[df["node_type"] == "Drug"]
    df_gene    = df[df["node_type"] == "Gene"]

    # Build matrices
    matrices = {}
    disease_matrix = build_overlap_matrix(df_disease, "Disease")
    drug_matrix    = build_overlap_matrix(df_drug,    "Drug")
    gene_matrix    = build_overlap_matrix(df_gene,    "Gene")

    # Overall = average of all three matrices
    overall_matrix = (disease_matrix + drug_matrix + gene_matrix) / 3
    overall_matrix = overall_matrix.round(4)

    matrices = {
        "Disease": disease_matrix,
        "Drug":    drug_matrix,
        "Gene":    gene_matrix,
        "Overall": overall_matrix,
    }

    # Build summary
    summary = build_summary(matrices)

    # Save to Excel with multiple sheets
    print(f"\nSaving to {OUTPUT_FILE}...")
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        disease_matrix.to_excel(writer, sheet_name="Disease_Overlap")
        drug_matrix.to_excel(   writer, sheet_name="Drug_Overlap")
        gene_matrix.to_excel(   writer, sheet_name="Gene_Overlap")
        overall_matrix.to_excel(writer, sheet_name="Overall_Overlap")
        summary.to_excel(       writer, sheet_name="Summary", index=False)

    print("Done!")
    print(f"\n── Summary ──")
    print(summary.to_string(index=False))
    print(f"\nFull results saved to: {OUTPUT_FILE}")
